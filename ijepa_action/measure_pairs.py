"""Measure, from the labels, how predictable each ordered training pair is -> runs/pairs/pair_measurements.npz.

For an ordered pair (before -> after), the measurements are:
- seen: the share of the after image's pixels with geometry that the before image saw. Each pixel is placed in 3D
  from its depth, projected into the before camera, and counts as seen if it lands inside the before image and the
  before depth there agrees within tol_rel * depth + tol_abs (nothing blocks it).
- unseen_structure, unseen_object: the unseen part, split by the after image's seg_semantic into structure (walls,
  floors, ceilings) and everything else. Both are shares of the after image's pixels with geometry, like seen, so
  seen + unseen_structure + unseen_object = 1.
- new_object_area, new_object_count: objects of the after image (seg_instance, not structure) of which at most
  known_share of their pixels was seen. Area is a share of the after image. The count only includes objects of at
  least min_object_area of the image.
- estimate: make_run_pairs.seen_estimate for the same pair, for comparison.
Pairs measured: both orders of every pair of clean training images in a room (the probe's test rooms excluded) within
distance_m of each other whose estimated seen share is at least min_estimate. make_run_pairs.py then filters on these
columns (run file key `measured`). CPU only, one process per room batch.
Camera conventions as in the dataset: R = quat_to_mat(quat_xyzw) maps camera to world; the camera looks along -z, y up;
depth is planar (along -z), in mm.
Usage: python measure_pairs.py [--distance_m 1.0] [--min_estimate 0.1] [--out runs/pairs/pair_measurements.npz]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

import make_run_pairs as mrp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STRUCTURE = ('walls', 'floors', 'ceilings')
COLUMNS = ('seen', 'unseen_structure', 'unseen_object', 'new_object_area', 'new_object_count', 'estimate')


def quat_to_mat(q):
    """same as branch_lib.quat_to_mat: (x, y, z, w) -> rotation matrix, camera to world"""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_image(base):
    """one image's camera, depth (m), and per pixel with geometry: world point, structure flag, object id"""
    meta = json.load(open(base + '.json'))
    depth = np.asarray(Image.open(base + '.depth.png')).astype(np.float32) / 1000.0
    sem = np.asarray(Image.open(base + '.seg_semantic.png'))
    inst = np.asarray(Image.open(base + '.seg_instance.png')).astype(np.int64)
    K, R, t = np.array(meta['K']), quat_to_mat(meta['quat_xyzw']), np.array(meta['position_m'])
    h, w = depth.shape
    v, u = np.mgrid[:h, :w] + 0.5
    ok = depth > 0
    ray = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones_like(u)], -1)
    world = ((ray * depth[..., None])[ok] @ R.T + t).astype(np.float32)
    names = meta['labels']['seg_semantic']
    struct_ids = np.array([int(k) for k, n in names.items() if n in STRUCTURE] or [-1])
    return {'K': K, 'R': R, 't': t, 'depth': depth, 'world': world, 'structure': np.isin(sem[ok], struct_ids),
            'inst': inst[ok]}


def measure(ctx, tgt, cfg):
    """measurements of the ordered pair ctx (before) -> tgt (after)"""
    K, R, t, d = ctx['K'], ctx['R'], ctx['t'], ctx['depth']
    h, w = d.shape
    p = (tgt['world'] - t) @ R  # into the before camera
    z = -p[:, 2]
    zi = 1.0 / np.maximum(z, 1e-6)
    u = K[0, 0] * p[:, 0] * zi + K[0, 2]
    v = -K[1, 1] * p[:, 1] * zi + K[1, 2]
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui, vi = np.clip(u, 0, w - 1).astype(np.int64), np.clip(v, 0, h - 1).astype(np.int64)
    seen = inside & (np.abs(d[vi, ui] - z) < cfg['tol_rel'] * z + cfg['tol_abs'])
    n = len(seen)
    st = tgt['structure']
    obj, seen_obj = tgt['inst'][~st], seen[~st]
    cnt = np.bincount(obj)
    frac = np.bincount(obj, weights=seen_obj, minlength=len(cnt)) / np.maximum(cnt, 1)
    new = (cnt > 0) & (frac <= cfg['known_share'])
    return (seen.mean(), (~seen & st).sum() / n, (~seen & ~st).sum() / n, cnt[new].sum() / n,
            int((new & (cnt >= cfg['min_object_area'] * d.size)).sum()))


def measure_rooms(job):
    """all ordered pairs of one batch of rooms -> rows (index into the job's pair list, measurements)"""
    root, paths, pairs, cfg = job
    cache = {}
    get = lambda i: cache[i] if i in cache else cache.setdefault(i, load_image(os.path.join(root, paths[i])))
    rows = np.zeros((len(pairs), 5))
    for k, (b, a) in enumerate(pairs):
        rows[k] = measure(get(b), get(a), cfg)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(ROOT, 'dataset'))
    ap.add_argument('--exclude_rooms', default=os.path.join(ROOT, 'probes', 'test_rooms.json'))
    ap.add_argument('--distance_m', type=float, default=1.0)
    ap.add_argument('--min_estimate', type=float, default=0.1)
    ap.add_argument('--tol_rel', type=float, default=0.05)
    ap.add_argument('--tol_abs', type=float, default=0.02)
    ap.add_argument('--known_share', type=float, default=0.2)
    ap.add_argument('--min_object_area', type=float, default=0.005)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=os.path.join(HERE, 'runs', 'pairs', 'pair_measurements.npz'))
    a = ap.parse_args()
    t0 = time.time()
    cfg = {k: getattr(a, k) for k in ('tol_rel', 'tol_abs', 'known_share', 'min_object_area')}
    paths, pose, room_of = mrp.load_images(a.dataset, set(json.load(open(a.exclude_rooms))))
    b, f, _, _, _ = mrp.pool(pose, room_of, {'distance_m': a.distance_m}, None, None)
    before, after = np.r_[b, f], np.r_[f, b]
    K0 = json.load(open(os.path.join(a.dataset, paths[0] + '.json')))['K']
    fov_h, fov_v = 2 * np.degrees(np.arctan(K0[0][2] / K0[0][0])), 2 * np.degrees(np.arctan(K0[1][2] / K0[1][1]))
    depth = mrp.scene_depths(a.dataset, paths, os.path.join(os.path.dirname(os.path.abspath(a.out)), 'scene_depth_m.npz'))
    est = mrp.seen_estimate(mrp.motion(pose, before, after), depth[before], fov_h, fov_v)
    keep = est >= a.min_estimate
    before, after, est = before[keep], after[keep], est[keep]
    order = np.argsort(room_of[before] * len(paths) + before, kind='stable')  # by room, then before image
    before, after, est = before[order], after[order], est[order]
    print(f'{len(paths):,} images; {len(before):,} ordered pairs within {a.distance_m:g} m with an estimated seen share '
          f'>= {a.min_estimate:g}', flush=True)

    # -- jobs: whole rooms, about 40 per worker, so each image is loaded once per job
    rooms = room_of[before]
    cuts = np.flatnonzero(np.r_[True, np.diff(rooms) != 0])
    groups = np.array_split(np.arange(len(cuts)), a.workers * 40)
    jobs, spans = [], []
    for g in groups:
        if len(g):
            lo = cuts[g[0]]
            hi = cuts[g[-1] + 1] if g[-1] + 1 < len(cuts) else len(before)
            jobs.append((a.dataset, paths, list(zip(before[lo:hi], after[lo:hi])), cfg))
            spans.append((lo, hi))
    rows = np.zeros((len(before), 5))
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(measure_rooms, jobs)):
            rows[spans[k][0]:spans[k][1]] = r
            if k % 40 == 0:
                print(f'  {spans[k][1]:,} / {len(before):,} pairs, {time.time() - t0:.0f} s', flush=True)
    settings = dict(cfg, distance_m=a.distance_m, min_estimate=a.min_estimate, structure=list(STRUCTURE),
                    dataset=a.dataset, exclude_rooms=a.exclude_rooms)
    np.savez(a.out, images=np.array(paths), before=before.astype(np.int32), after=after.astype(np.int32),
             seen=rows[:, 0].astype(np.float32), unseen_structure=rows[:, 1].astype(np.float32),
             unseen_object=rows[:, 2].astype(np.float32), new_object_area=rows[:, 3].astype(np.float32),
             new_object_count=rows[:, 4].astype(np.uint16), estimate=est.astype(np.float32),
             settings=json.dumps(settings))
    print(f'wrote {a.out}: {len(before):,} pairs in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
