"""Foothold pairs: every thing the target shows needs a foothold in the context -> a pair list and its measurements.

This implements the foothold concept and the owner's rules 1 and 2 in PAIR_FILTER_PLAN.md.

Candidates: every ordered pair (context -> target) of clean training images in one room, with the probe's test rooms
excluded, such that:
- the camera distance (3D, height included) is <= distance_m, plus 1.5 cm because poses are whole cm;
- |turn| + |look| <= rotation_deg.
Both orders of a pair are judged separately.

Rule 1, neutral context for looks: if the target looks up or down (its pitch is outside the start views' range,
-15 to -5 deg), the context's pitch must be inside that range.

The foothold rule judges every thing in the target that covers >= min_thing of the target image (smaller specks are
ignored). There are three kinds of thing:
- Surface faces. Structure pixels (seg_semantic walls / floors / ceilings) are split into faces by their world normal
  (normal.png) and their plane: the face's normal n and offset d = n . X, from each pixel's 3D point X. So the floor,
  the ceiling and each wall plane are separate faces. A face has a foothold if
      new part <= face_k x context part   (the owner's choice, 2026-11-05: face_k = 5)
  - new part: the face's target pixels the context did not see, as a share of the target image;
  - context part: the same face (normal within face_angle_deg, plane within face_offset_m) as a share of the context
    image.
  A surface may grow by at most face_k times what the context showed of it. A surface the context did not show at
  all, which then has a new part, has no foothold.
- Objects: every other instance in seg_instance, unlabelled included. Foothold if >= object_seen of the object's target
  pixels were seen in the context.
- Outside: pixels without geometry (sky / outdoors through windows). Their view direction is turned into the context
  camera. Foothold if >= object_seen of them land on context pixels that also have no geometry.

A pair passes if rule 1 holds and the target area of judged things without a foothold is <= max_no_foothold of the
image. needed_k is stored for every pair: the smallest face_k at which it would pass (inf if its objects / outside
alone fail it). So a pair passes at any k iff rule1 and needed_k <= k, and a different k needs no new measurement.
needed_k_obj10 / needed_k_noobj: the same with objects and outside judged at 10% seen / left out.

Seen (as in measure_pairs.py): a target pixel is placed in 3D from its depth and projected into the context camera. It
counts as seen if it lands inside the context image and the context depth there agrees within
tol_rel * depth + tol_abs. One change from measure_pairs.py: a match at one of the 8 neighbouring pixels also counts,
so thin objects do not speckle.

Outputs, in runs/pairs/:
- <name>_measurements.npz: every candidate with its columns.
- <name>.npz: the pairs that pass, in the training loader's format (images, before, after, action, cell, cell_names,
  action_keys, settings). Pairs only, with no same-image examples.
- <name>.json: the report.
CPU only.
Usage: python foothold_pairs.py [--distance_m 1.0] [--rotation_deg 45] [--workers 6] [--rooms N (a quick test)]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

import make_run_pairs as mrp
from measure_pairs import quat_to_mat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STRUCTURE = ('walls', 'floors', 'ceilings')
NEUTRAL_PITCH = (-15, -5)  # the start views' pitch range (dataset/README.md); turns and steps keep it
DEFAULTS = dict(min_thing=0.01, face_k=5.0, face_angle_deg=25.0, face_offset_m=0.15,
                object_seen=0.2, max_no_foothold=0.05, tol_rel=0.05, tol_abs=0.02)
KIND_NAMES = ('none', 'surface', 'object', 'outside')
CELLS = ('single: step', 'single: turn', 'single: look', 'combined: turn + look', 'combined: step + turn/look')
NB = [(du, dv) for du in (-1, 0, 1) for dv in (-1, 0, 1)]


def load_image(base, cfg):
    """one image: camera, depth, and per pixel with geometry its world point, normal, structure face, instance; the
    world directions of the pixels without geometry; the class / instance names"""
    meta = json.load(open(base + '.json'))
    depth = np.asarray(Image.open(base + '.depth.png')).astype(np.float32) / 1000.0
    sem = np.asarray(Image.open(base + '.seg_semantic.png'))
    inst = np.asarray(Image.open(base + '.seg_instance.png')).astype(np.int64)
    nrm = np.asarray(Image.open(base + '.normal.png')).astype(np.float32) / 127.5 - 1.0
    K, R, t = np.array(meta['K']), quat_to_mat(meta['quat_xyzw']), np.array(meta['position_m'])
    h, w = depth.shape
    v, u = np.mgrid[:h, :w] + 0.5
    ok = depth > 0
    ray = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones_like(u)], -1)
    world = ((ray * depth[..., None])[ok] @ R.T + t).astype(np.float32)
    sky = ray[~ok] @ R.T
    sky /= np.linalg.norm(sky, axis=1, keepdims=True) + 1e-9
    names = meta['labels']['seg_semantic']
    struct_ids = np.array([int(k) for k, n in names.items() if n in STRUCTURE] or [-1])
    struct = np.isin(sem[ok], struct_ids)
    normal = nrm[ok]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
    face, faces = split_faces(world, normal, struct, h * w, cfg)
    return {'K': K, 'R': R, 't': t, 'depth': depth, 'ok': ok, 'world': world, 'normal': normal, 'struct': struct,
            'inst': inst[ok], 'face': face, 'faces': faces, 'sky': sky.astype(np.float32),
            'inst_names': meta['labels']['seg_instance'], 'n_px': h * w}


def split_faces(world, normal, struct, n_px, cfg):
    """greedy split of the structure pixels into planar faces -> face id per pixel (-1 = not structure, or a piece too
    small to judge) and the faces' (normal, offset)"""
    face = np.full(len(world), -1, np.int64)
    faces = []
    rem = np.flatnonzero(struct)
    min_px = max(1, int(0.5 * cfg['min_thing'] * n_px))
    cos_a = np.cos(np.radians(cfg['face_angle_deg']))
    while len(rem) >= min_px:
        q = np.round(normal[rem] * 3).astype(np.int64) + 3  # coarse direction cells
        key = (q[:, 0] * 7 + q[:, 1]) * 7 + q[:, 2]
        mode = np.bincount(key).argmax()
        n0 = normal[rem[key == mode]].mean(0)
        n0 /= np.linalg.norm(n0) + 1e-9
        close = rem[normal[rem] @ n0 > cos_a]
        d = world[close] @ n0
        lo = np.floor(d.min() / 0.1)
        hist = np.bincount((np.floor(d / 0.1) - lo).astype(np.int64))
        d0 = (hist.argmax() + lo + 0.5) * 0.1
        d0 = np.median(d[np.abs(d - d0) < cfg['face_offset_m']])
        mem = close[np.abs(d - d0) < cfg['face_offset_m']]
        if len(mem) < min_px:  # the densest direction forms no face: drop it so the loop ends
            rem = rem[key != mode]
            continue
        face[mem] = len(faces)
        faces.append((n0.astype(np.float32), float(d0)))
        rem = np.setdiff1d(rem, mem, assume_unique=True)
    return face, faces


def project(ctx, pts):
    """context pixel coordinates (int) of camera-frame points, and whether they land in front of and inside the image"""
    K = ctx['K']
    h, w = ctx['depth'].shape
    z = -pts[:, 2]
    zi = 1.0 / np.maximum(z, 1e-6)
    u = K[0, 0] * pts[:, 0] * zi + K[0, 2]
    v = -K[1, 1] * pts[:, 1] * zi + K[1, 2]
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return np.clip(u, 0, w - 1).astype(np.int64), np.clip(v, 0, h - 1).astype(np.int64), z, inside


def seen_mask(ctx, tgt, cfg):
    """per target pixel with geometry: was it visible in the context (3x3 neighbourhood depth test)"""
    ui, vi, z, inside = project(ctx, (tgt['world'] - ctx['t']) @ ctx['R'])
    h, w = ctx['depth'].shape
    tol = cfg['tol_rel'] * z + cfg['tol_abs']
    seen = np.zeros(len(z), bool)
    for du, dv in NB:
        dd = ctx['depth'][np.clip(vi + dv, 0, h - 1), np.clip(ui + du, 0, w - 1)]
        seen |= (dd > 0) & (np.abs(dd - z) < tol)
    return seen & inside


def sky_seen(ctx, tgt):
    """per target pixel without geometry: does its direction land on a context pixel without geometry"""
    if len(tgt['sky']) == 0:
        return np.zeros(0, bool)
    ui, vi, _, inside = project(ctx, tgt['sky'] @ ctx['R'])
    h, w = ctx['depth'].shape
    out = np.zeros(len(ui), bool)
    for du, dv in NB:
        out |= ~ctx['ok'][np.clip(vi + dv, 0, h - 1), np.clip(ui + du, 0, w - 1)]
    return out & inside


def things(ctx, tgt, cfg):
    """every judged thing of the target -> list of (kind, name, target share, seen share, context share, foothold)"""
    n_px = tgt['n_px']
    seen = seen_mask(ctx, tgt, cfg)
    out = []
    # -- surface faces
    cos_a = np.cos(np.radians(cfg['face_angle_deg']))
    cnt = np.bincount(tgt['face'][tgt['face'] >= 0], minlength=len(tgt['faces']))
    hit = np.bincount(tgt['face'][tgt['face'] >= 0], weights=seen[tgt['face'] >= 0], minlength=len(tgt['faces']))
    cs = ctx['struct']
    for k, (n0, d0) in enumerate(tgt['faces']):
        share = cnt[k] / n_px
        if share < cfg['min_thing']:
            continue
        s = hit[k] / cnt[k]
        same = (ctx['normal'][cs] @ n0 > cos_a) & (np.abs(ctx['world'][cs] @ n0 - d0) < cfg['face_offset_m'])
        c = same.sum() / n_px
        out.append((1, face_name(n0), share, s, c, bool(share * (1 - s) <= cfg['face_k'] * c)))
    # -- objects
    obj, so = tgt['inst'][~tgt['struct']], seen[~tgt['struct']]
    if len(obj):
        oc = np.bincount(obj)
        oh = np.bincount(obj, weights=so, minlength=len(oc))
        for i in np.flatnonzero(oc >= cfg['min_thing'] * n_px):
            s = oh[i] / oc[i]
            out.append((2, tgt['inst_names'].get(str(i), str(i)), oc[i] / n_px, s, np.nan, bool(s >= cfg['object_seen'])))
    # -- outside
    if len(tgt['sky']) >= cfg['min_thing'] * n_px:
        s = sky_seen(ctx, tgt).mean()
        out.append((3, 'outside', len(tgt['sky']) / n_px, s, np.nan, bool(s >= cfg['object_seen'])))
    return out, seen.mean()


def face_name(n0):
    if n0[2] > 0.8:
        return 'floor'
    if n0[2] < -0.8:
        return 'ceiling'
    return f'wall facing {np.degrees(np.arctan2(n0[1], n0[0])) % 360:.0f} deg'


def surface_ratio(x):
    """a surface thing's new part / context part (0 if nothing is new, inf if the context shows none of it)"""
    new = x[2] * (1 - x[3])
    return 0.0 if new <= 0 else (np.inf if x[4] <= 0 else new / x[4])


def needed_k(th, allowance, object_seen=None, objects=True):
    """smallest face_k at which the pair's things pass (inf: its objects / outside alone exceed the allowance).
    object_seen: judge objects and outside at this seen share instead of the run's object_seen; objects=False: leave
    objects and outside out (surfaces only)."""
    if not objects:
        cum = 0.0
    elif object_seen is None:
        cum = sum(x[2] for x in th if x[0] != 1 and not x[5])
    else:
        cum = sum(x[2] for x in th if x[0] != 1 and x[3] < object_seen)
    if cum > allowance:
        return np.inf
    for r, area in sorted(((surface_ratio(x), x[2]) for x in th if x[0] == 1), reverse=True):
        if r == 0:
            break
        if cum + area <= allowance:  # this face may fail: the allowance still covers it
            cum += area
            continue
        return r
    return 0.0


def measure(ctx, tgt, cfg):
    """columns of one ordered pair: seen, no-foothold area, per-kind no-foothold area (surface, object, outside),
    worst failing thing (kind, target share), needed k; needed k with objects judged at 10% seen; needed k with the
    object rule off"""
    th, seen = things(ctx, tgt, cfg)
    fail = [x for x in th if not x[5]]
    per_kind = [sum(x[2] for x in fail if x[0] == k) for k in (1, 2, 3)]
    worst = max(fail, key=lambda x: x[2]) if fail else (0, '', 0.0)
    al = cfg['max_no_foothold']
    return [seen, sum(per_kind)] + per_kind + [worst[0], worst[2], needed_k(th, al), needed_k(th, al, object_seen=0.1),
                                               needed_k(th, al, objects=False)]


def measure_room(job):
    root, paths, pairs, cfg = job
    cache = {}
    get = lambda i: cache[i] if i in cache else cache.setdefault(i, load_image(os.path.join(root, paths[i]), cfg))
    rows = np.zeros((len(pairs), 10))
    for k, (b, a) in enumerate(pairs):
        rows[k] = measure(get(b), get(a), cfg)
    return rows


def candidates(pose, room_of, distance_m, rotation_deg):
    """every ordered pair in a room inside the caps -> before, after, motion"""
    B, A = [], []
    for r in np.unique(room_of[room_of >= 0]):  # -1 = a room left out (--rooms)
        idx = np.flatnonzero(room_of == r)
        b, a = np.meshgrid(idx, idx, indexing='ij')
        b, a = b[b != a], a[b != a]
        m = mrp.motion(pose, b, a)
        rot = np.abs(m[:, 0]) + np.abs(m[:, 1])
        dist = np.sqrt((m[:, 2:].astype(np.float64) ** 2).sum(1))
        keep = (rot <= rotation_deg) & (dist <= distance_m + 0.015)
        B.append(b[keep])
        A.append(a[keep])
    b, a = np.concatenate(B), np.concatenate(A)
    return b, a, mrp.motion(pose, b, a)


def cell_of(m):
    """single: step / turn / look; combined: turn + look / step + turn or look"""
    turn, look = m[:, 0] != 0, m[:, 1] != 0
    step = np.sqrt((m[:, 2:].astype(np.float64) ** 2).sum(1)) > 0.015
    cell = np.where(step & ~turn & ~look, 0, np.where(~step & turn & ~look, 1, np.where(~step & ~turn & look, 2,
                    np.where(~step, 3, 4))))
    return cell.astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(ROOT, 'dataset'))
    ap.add_argument('--exclude_rooms', default=os.path.join(ROOT, 'probes', 'test_rooms.json'))
    ap.add_argument('--distance_m', type=float, default=1.0)
    ap.add_argument('--rotation_deg', type=float, default=45.0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--rooms', type=int, default=None, help='only the first N rooms (a quick test; writes *_test files)')
    ap.add_argument('--name', default=None)
    for k, v in DEFAULTS.items():
        ap.add_argument('--' + k, type=float, default=v)
    a = ap.parse_args()
    t0 = time.time()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    name = a.name or f'foothold_rot{a.rotation_deg:g}_dist{a.distance_m:g}' + ('_test' if a.rooms else '')
    out = os.path.join(HERE, 'runs', 'pairs', name)
    paths, pose, room_of = mrp.load_images(a.dataset, set(json.load(open(a.exclude_rooms))))
    if a.rooms:
        keep_rooms = np.unique(room_of)[:a.rooms]
        room_of = np.where(np.isin(room_of, keep_rooms), room_of, -1)
    before, after, m = candidates(pose, room_of, a.distance_m, a.rotation_deg)
    print(f'{len(paths):,} images; {len(before):,} ordered candidate pairs (distance <= {a.distance_m:g} m, '
          f'|turn| + |look| <= {a.rotation_deg:g} deg)', flush=True)

    # -- rule 1: a target that looks up or down needs a neutral context
    lo, hi = NEUTRAL_PITCH
    neutral = (pose[:, 4] >= lo) & (pose[:, 4] <= hi)
    rule1 = neutral[before] | neutral[after]

    # -- the foothold measurements, one job per room
    order = np.argsort(room_of[before], kind='stable')
    before, after, m, rule1 = before[order], after[order], m[order], rule1[order]
    cuts = np.r_[np.flatnonzero(np.r_[True, np.diff(room_of[before]) != 0]), len(before)]
    jobs = [(a.dataset, paths, list(zip(before[lo_:hi_], after[lo_:hi_])), cfg) for lo_, hi_ in zip(cuts[:-1], cuts[1:])]
    rows = np.zeros((len(before), 10))
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(measure_room, jobs)):
            rows[cuts[k]:cuts[k + 1]] = r
            if k % 10 == 0:
                print(f'  room {k + 1} / {len(jobs)}: {cuts[k + 1]:,} / {len(before):,} pairs, {time.time() - t0:.0f} s',
                      flush=True)
    passed = rule1 & (rows[:, 1] <= cfg['max_no_foothold'])
    # -- the stored needed k must give the same decision as the rule at face_k (up to float rounding at the boundary)
    by_k = rule1 & (rows[:, 7] <= cfg['face_k'])
    mismatch = int((passed != by_k).sum())
    assert mismatch <= max(5, len(passed) // 100000), f'needed_k disagrees with the rule on {mismatch} pairs'
    cell = cell_of(m)
    settings = dict(cfg, pairing='foothold', distance_m=a.distance_m, rotation_deg=a.rotation_deg,
                    neutral_pitch=list(NEUTRAL_PITCH), structure=list(STRUCTURE), dataset=a.dataset,
                    exclude_rooms=a.exclude_rooms, caps={'distance_m': a.distance_m, 'rotation_deg': a.rotation_deg},
                    action_scale=[60, 60, 1.0, 1.0, 0.4])
    np.savez(out + '_measurements.npz', images=np.array(paths), before=before.astype(np.int32),
             after=after.astype(np.int32), action=m, cell=cell, cell_names=np.array(CELLS), rule1=rule1,
             seen=rows[:, 0].astype(np.float32), no_foothold=rows[:, 1].astype(np.float32),
             no_foothold_surface=rows[:, 2].astype(np.float32), no_foothold_object=rows[:, 3].astype(np.float32),
             no_foothold_outside=rows[:, 4].astype(np.float32), worst_kind=rows[:, 5].astype(np.uint8),
             worst_area=rows[:, 6].astype(np.float32), needed_k=rows[:, 7], needed_k_obj10=rows[:, 8], needed_k_noobj=rows[:, 9], passed=passed,
             settings=json.dumps(settings))
    p = np.flatnonzero(passed)
    np.savez(out + '.npz', images=np.array(paths), before=before[p].astype(np.int32), after=after[p].astype(np.int32),
             action=m[p], cell=cell[p], cell_names=np.array(CELLS), action_keys=np.array(mrp.ACTION_KEYS),
             settings=json.dumps(settings))
    fails = ~passed & rule1
    report = {'settings': settings, 'candidates': int(len(before)), 'passed': int(passed.sum()),
              'needed_k_mismatch': mismatch,
              'failed_rule1': int((~rule1).sum()), 'failed_foothold': int(fails.sum()),
              'failed_foothold_by_worst_thing': {KIND_NAMES[k]: int((fails & (rows[:, 5] == k)).sum()) for k in (1, 2, 3)},
              'cells': [{'cell': c, 'candidates': int((cell == i).sum()), 'passed': int((passed & (cell == i)).sum())}
                        for i, c in enumerate(CELLS)],
              'seconds': round(time.time() - t0, 1)}
    with open(out + '.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != 'settings'}, indent=1))
    print(f'wrote {out}.npz, {out}_measurements.npz, {out}.json')


if __name__ == '__main__':
    main()
