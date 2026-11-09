"""Training set for one action-conditioned I-JEPA run -> an .npz of unique examples, plus a report.

Every example is (before image, after image, motion from before to after), and no two examples are the same. The
motion is d_yaw_deg, d_pitch_deg, d_forward_m, d_lateral_m, d_height_m, with the conventions of ../make_room_pairs.py:
- yaw wrapped to [-180, 180), + = after is turned left;
- pitch + = after looks further up;
- forward / lateral in the before camera's horizontal frame, lateral + = left;
- height + = after is higher.
Poses come from the image names (whole cm and degrees; make_room_pairs.py checks they equal each image's json).

A run file (runs/*.yaml) sets how the set is built (`pairing`) and the rules its pairs follow.

pairing: sampled (the default)
- seed, magnitude, base_samples: the training set has round(magnitude * base_samples) examples. base_samples is the
  number of training images of the single-image I-JEPA baseline, so magnitude 1 = as many examples as the baseline
  has images, 2 = twice as many. The training goes over this set once per epoch, as the baseline goes over its images.
- same_image: share of the examples whose before and after are one image, with motion 0 (each image at most once).
- Counts are exact: each share becomes a whole number of examples (largest remainder, level by level). Each cell then
  draws without replacement. If a cell has fewer pairs than it needs, the program prints the table and stops without
  writing anything, so the run file can be changed (wider caps, other weights, smaller magnitude). In the table,
  "available" is the cell's pairs times the directions in use (x2 when both are), and "used" is the share of the pairs
  the busier direction takes (with a 50/50 split, examples / available). The table also gives the largest magnitude
  the run file allows.

pairing: start_to_move
- Every training image once alone (same image, motion 0; same_image: all), plus every anchor's start view (the
  context) paired with each of its own move images (the target) whose single move is inside the caps. Each pair is one
  generator move, always in the generated direction; the caps are the only other setting. No sampling: the set is all
  of those, shuffled with the seed.

pairing: each_image_once
- Every training image is in the set twice: once as a same-image example (motion 0), and once as the before image of
  one action pair. The set has 2 x images examples; magnitude, base_samples and same_image do not apply.
- The shares below are targets to come as close to as possible, not requirements. Each image's pair is chosen in three
  steps:
  1. images are matched to cells (and directions) by a maximum flow, so as many images as possible land in a cell that
     still needs examples;
  2. an image that does not fit goes to the cell, among those it has a partner in, that is furthest below its target;
  3. an image with no partner inside the caps gets the partner that goes past the caps least ("outside caps").
  Inside its cell, the partner is drawn at random. The table gives each cell's target and what it got.
- seen_share (optional, either way of building): instead of rotation / distance bins and a 50/50 direction flip, every
  ORDERED pair gets an estimated share of the after image that the before image saw (seen_estimate: the camera's
  field of view, the motion, and the before image's median depth). bins: its bin edges; the first edge is the floor,
  and an order below it is not a candidate, so the direction follows the estimate (a step forward stays, the same
  pair swapped may not). Cells are single rotation / single translation / mixed by seen bin, with an equal share per
  bin (or bin_weights). With each_image_once, an image with no candidate gets, among its partners inside the caps, the
  one with the highest estimate (below the floor); with sampled, a cell short of candidates stops the run as usual.
  The median depths are cached in pairs/scene_depth_m.npz.
- measured (optional, either way of building): like seen_share, but on measure_pairs.py's measurements from the labels
  instead of the estimate. file: the measurement file, relative to the run file. An ordered pair is a candidate if
  seen >= keep_if_seen, or if seen >= or_if_seen and new objects cover at most and_new_objects_at_most of the after
  image. bins: over the measured seen share, starting at the lower of the two thresholds. With each_image_once, an
  image with no candidate gets its measured partner inside the caps with the highest seen share.

Pair rules (both ways of building):
- backward: share of the pair examples that run after -> before. Forward is the order of the two images in the room's
  index.jsonl; for an anchor's start and one of its moves that is start -> move, the move as generated. A pair can be
  in the set once each way.
- caps: |turn| at most turn_deg, |look| at most look_deg, |turn| + |look| at most rotation_deg, and camera distance
  (3D, height included) at most distance_m. Pairs beyond any cap are left out.
- kinds: shares of the pair examples that are a single movement or mixed. A single movement is a pure rotation (same
  position) or a pure translation (same yaw and pitch); mixed changes both. single_split: rotation vs translation
  inside single movements.
- rotation_bins (over |turn| + |look|), distance_bins: bin edges, each bin (lo, hi] getting an equal share, or the
  shares in rotation_bin_weights / distance_bin_weights. Pure rotations are spread over the rotation bins, pure
  translations over the distance bins, mixed pairs over the rotation x distance grid. A bin with no pairs gives its
  share to the other bins of its group. The bins must cover the caps: if a pair inside the caps falls outside them,
  the program stops.
- dataset, exclude_rooms: paths; relative ones are read from the run file's folder.
CPU only, a few seconds.
Usage: python make_run_pairs.py runs/<run>.yaml [--seed S] [--magnitude M] [--out file.npz]
       -> runs/pairs/<run>_seed<S>[_mag<M>].npz and .json (the report)
"""
import argparse
import json
import os
import re
import time
from multiprocessing import Pool

import numpy as np
import yaml
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

STEM_RE = re.compile(r'__x([+-]?\d+)_y([+-]?\d+)_z([+-]?\d+)_yaw([+-]?\d+)_p([+-]?\d+)$')
ACTION_KEYS = ('d_yaw_deg', 'd_pitch_deg', 'd_forward_m', 'd_lateral_m', 'd_height_m')


def load_images(root, exclude, details=False):
    """Clean images of the included rooms, in index.jsonl order -> paths ("scene/room/stem"), poses (n, 5) int64
    (x, y, z in cm; yaw, pitch in deg), room id of each image; with details also each image's anchor
    ("scene/room/anchor stem") and generator move ("start", "turn_left", ...)."""
    with open(os.path.join(root, 'quality_flags.json')) as f:
        flags = json.load(f)
    paths, poses, room_of, rooms, anchors, moves = [], [], [], {}, [], []
    for scene in sorted(os.listdir(root)):
        index_file = os.path.join(root, scene, 'index.jsonl')
        if not os.path.isfile(index_file):
            continue
        with open(index_file) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                room = f"{scene}/{r['room']}"
                if room in flags['rooms'] or f"{room}/{r['anchor']}" in flags['anchors'] or room in exclude:
                    continue
                paths.append(f"{room}/{r['stem']}")
                poses.append([int(g) for g in STEM_RE.search(r['stem']).groups()])
                room_of.append(rooms.setdefault(room, len(rooms)))
                anchors.append(f"{room}/{r['anchor']}")
                moves.append(r['move'])
    out = (paths, np.array(poses, np.int64), np.array(room_of, np.int64))
    return out + (np.array(anchors), np.array(moves)) if details else out


def start_to_move(cfg, rng, dataset, exclude, out, run_file, seed, t0):
    """pairing: start_to_move -> writes the set: every image once alone, plus every anchor's start view paired with each
    of its own move images inside the caps (start = context, move = target)."""
    paths, pose, room_of, anchor, move = load_images(dataset, exclude, details=True)
    start_of = {anchor[i]: i for i in np.flatnonzero(move == 'start')}
    mv = np.flatnonzero(move != 'start')
    if any(anchor[i] not in start_of for i in mv):
        raise SystemExit('a move image whose start view is not in the clean set')
    before, after = np.array([start_of[anchor[i]] for i in mv], np.int64), mv
    m = motion(pose, before, after)
    turn, look, dist = np.abs(m[:, 0]), np.abs(m[:, 1]), np.sqrt((m[:, 2:].astype(np.float64) ** 2).sum(1))
    caps = cfg['caps']
    # -- positions are stored in whole cm, so a 100 cm step can measure up to ~1.01 m: allow 1.5 cm over the cap
    keep = ((turn <= caps.get('turn_deg', 180)) & (look <= caps.get('look_deg', 180))
            & (turn + look <= caps.get('rotation_deg', 360)) & (dist <= caps.get('distance_m', np.inf) + 0.015))
    before, after = before[keep], after[keep]
    kinds = sorted(set(move[mv]))
    cell_names = kinds + ['same image']
    images = np.arange(len(paths))
    ex_b, ex_a = np.r_[before, images], np.r_[after, images]
    ex_cell = np.r_[[kinds.index(x) for x in move[after]], np.full(len(images), len(kinds))]
    shuffle = rng.permutation(len(ex_b))
    ex_b, ex_a, ex_cell = ex_b[shuffle].astype(np.int32), ex_a[shuffle].astype(np.int32), ex_cell[shuffle].astype(np.uint16)
    action = motion(pose, ex_b, ex_a)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    settings = dict(cfg, seed=seed, run_file=os.path.abspath(run_file))
    np.savez(out, images=np.array(paths), before=ex_b, after=ex_a, action=action, cell=ex_cell,
             cell_names=np.array(cell_names), action_keys=np.array(ACTION_KEYS), settings=json.dumps(settings))
    report = [{'cell': k, 'pairs': int((move[after] == k).sum()), 'of': int((move[mv] == k).sum())} for k in kinds]
    summary = {'examples': len(ex_b), 'same_image': len(images), 'pair_examples': len(before),
               'move_images': len(mv), 'anchors': len(start_of), 'seconds': round(time.time() - t0, 1)}
    with open(os.path.splitext(out)[0] + '.json', 'w') as f:
        json.dump({'settings': settings, 'summary': summary, 'cells': report}, f, indent=1)
    print(f'{os.path.splitext(os.path.basename(run_file))[0]}: start_to_move, seed {seed} -> {len(ex_b):,} examples = '
          f'{len(images):,} same-image + {len(before):,} start -> move pairs ({len(start_of):,} anchors)')
    for r in report:
        print(f'  {r["cell"]:14s} {r["pairs"]:6,d} of {r["of"]:6,d}')
    print(f'wrote {out} ({summary["seconds"]} s)')


def motion(pose, before, after):
    """(n, 5) float32 motion from each before image to its after image"""
    pb, pa = pose[before], pose[after]
    dx, dy = (pa[:, 0] - pb[:, 0]) / 100.0, (pa[:, 1] - pb[:, 1]) / 100.0
    th = np.deg2rad(pb[:, 3].astype(np.float64))
    c, s = np.cos(th), np.sin(th)
    out = np.stack([(pa[:, 3] - pb[:, 3] + 180) % 360 - 180, pa[:, 4] - pb[:, 4],
                    dx * c + dy * s, -dx * s + dy * c, (pa[:, 2] - pb[:, 2]) / 100.0], 1)
    return (out + 0.0).astype(np.float32)  # + 0.0 turns -0.0 into 0.0


def to_bin(x, edges):
    """bin k holds (edges[k], edges[k + 1]]; -1 outside"""
    k = np.searchsorted(edges, x, side='left') - 1
    return np.where((x > edges[0]) & (x <= edges[-1]), k, -1)


def turn_look_dist(d):
    """pose differences (n, 5) -> |turn| and |look| in whole degrees, camera distance in m"""
    return np.abs((d[:, 3] + 180) % 360 - 180), np.abs(d[:, 4]), np.sqrt((d[:, :3] ** 2).sum(1)) / 100.0


def pool(pose, room_of, caps, rot_edges, dist_edges):
    """Every unordered pair of images in a room (forward order: the earlier image in index.jsonl first) inside the caps
    -> before, after, kind (0 pure rotation, 1 pure translation, 2 mixed), rotation bin, distance bin."""
    order = np.argsort(room_of, kind='stable')
    starts = np.flatnonzero(np.r_[True, np.diff(room_of[order]) != 0, True])
    out = []
    for lo, hi in zip(starts[:-1], starts[1:]):
        idx = order[lo:hi]
        i, j = np.triu_indices(len(idx), 1)
        b, a = idx[i], idx[j]
        d = pose[a] - pose[b]
        turn, look, dist = turn_look_dist(d)
        same_rot, same_pos = (turn == 0) & (look == 0), (d[:, :3] == 0).all(1)
        keep = (~(same_rot & same_pos) & (turn <= caps.get('turn_deg', 180)) & (look <= caps.get('look_deg', 180))
                & (turn + look <= caps.get('rotation_deg', 360)) & (dist <= caps.get('distance_m', np.inf) + 1e-9))
        kind = np.where(same_pos, 0, np.where(same_rot, 1, 2))
        nobin = np.full(keep.sum(), -1)
        out.append((b[keep], a[keep], kind[keep],
                    nobin if rot_edges is None else to_bin((turn + look)[keep], rot_edges),
                    nobin if dist_edges is None else to_bin(dist[keep], dist_edges)))
    return [np.concatenate(c) for c in zip(*out)]


def split_count(n, shares):
    """n -> whole counts in proportion to shares that sum to n (largest remainder)"""
    shares = np.asarray(shares, np.float64)
    raw = n * shares / shares.sum()
    out = np.floor(raw).astype(np.int64)
    out[np.argsort(-(raw - out), kind='stable')[:n - out.sum()]] += 1
    return out


def cell_targets(cfg, cells, n_pairs):
    """pair examples -> exact counts per cell and direction, level by level: single / mixed -> rotation / translation
    -> cells; then backward, with the run's total exact (odd cells take turns on the extra example)"""
    n_group = dict(zip(['single', 'mixed'], split_count(n_pairs, [cfg['kinds']['single'], cfg['kinds']['mixed']])))
    split = cfg.get('single_split', {'rotation': 0.5, 'translation': 0.5})
    n_group['single rotation'], n_group['single translation'] = split_count(
        n_group.pop('single'), [split['rotation'], split['translation']])
    n_cell = np.zeros(len(cells), np.int64)
    for g, n in n_group.items():
        members = [c for c, cell in enumerate(cells) if cell[1] == g and len(cell[3]) and cell[2] > 0]
        if n and not members:
            raise SystemExit(f'no pairs inside the caps for {g}')
        if members:
            n_cell[members] = split_count(n, [cells[c][2] for c in members])
    backward = cfg.get('backward', 0.0)  # with seen_share the direction comes from the seen share instead
    n_bwd = np.floor(n_cell * backward).astype(np.int64)
    extra = split_count(int(n_pairs), [1 - backward, backward])[1] - n_bwd.sum()
    n_bwd[np.argsort(-(n_cell * backward - n_bwd), kind='stable')[:extra]] += 1
    return n_group, n_cell, n_cell - n_bwd, n_bwd


def closest_outside(pose, room_of, i, caps):
    """the image in i's room that goes past the caps least (each cap's excess as a share of the cap, summed)"""
    js = np.flatnonzero((room_of == room_of[i]) & (np.arange(len(room_of)) != i))
    turn, look, dist = turn_look_dist(pose[js] - pose[i])
    excess = (np.maximum(turn - caps['turn_deg'], 0) / caps['turn_deg']
              + np.maximum(look - caps['look_deg'], 0) / caps['look_deg']
              + np.maximum(turn + look - caps['rotation_deg'], 0) / caps['rotation_deg']
              + np.maximum(dist - caps['distance_m'], 0) / caps['distance_m'])
    return js[np.argmin(excess)]


def assign_one_each(rng, n, img, partner, group, target, fallback):
    """One candidate per image, as close to the per-group targets as possible. Candidates: image img[j] (the before
    image) with partner[j] in group[j] (0 .. len(target) - 1). -> partner of each image, its group (len(target) =
    fallback, the image had no candidate), and per group how many images have a candidate there."""
    K = len(target)
    key = img * K + group
    order = np.argsort(key, kind='stable')
    key_sorted = key[order]
    uniq = np.unique(key_sorted)
    u_img, u_cd = uniq // K, uniq % K  # sorted by image, then group

    # -- 1. maximum flow: source -> image (1) -> group it has a candidate in (1) -> sink (that group's target)
    perm = rng.permutation(n)  # random node order, so ties do not follow the index order
    sink = n + K + 1
    use, cds = target[u_cd] > 0, np.flatnonzero(target > 0)
    rows = np.r_[np.zeros(n, np.int64), 1 + perm[u_img[use]], 1 + n + cds]
    cols = np.r_[1 + perm, 1 + n + u_cd[use], np.full(len(cds), sink)]
    cap = np.r_[np.ones(n + use.sum(), np.int32), target[cds].astype(np.int32)]
    flow = maximum_flow(csr_matrix((cap, (rows, cols)), shape=(sink + 1, sink + 1)), 0, sink, method='dinic')
    flow = flow.flow.tocoo()
    hit = (flow.data > 0) & (flow.row >= 1) & (flow.row <= n) & (flow.col > n) & (flow.col < sink)
    assign = np.full(n, -1)
    assign[np.argsort(perm)[flow.row[hit] - 1]] = flow.col[hit] - 1 - n
    count = np.bincount(assign[assign >= 0], minlength=K)

    # -- 2. images that did not fit: the group furthest below its target, among those they have a candidate in
    lo, hi = np.searchsorted(u_img, np.arange(n)), np.searchsorted(u_img, np.arange(n), side='right')
    for i in rng.permutation(np.flatnonzero((assign < 0) & (hi > lo))):
        opts = u_cd[lo[i]:hi[i]]
        k = opts[np.argmin((count[opts] + 1) / np.maximum(target[opts], 1e-9))]
        assign[i] = k
        count[k] += 1

    # -- partner: a random one among the image's candidates in its group
    out_partner, out_group = np.empty(n, np.int64), np.empty(n, np.int64)
    ok = np.flatnonzero(assign >= 0)
    k = ok * K + assign[ok]
    a, b = np.searchsorted(key_sorted, k), np.searchsorted(key_sorted, k, side='right')
    out_partner[ok] = partner[order[a + (rng.random(len(k)) * (b - a)).astype(np.int64)]]
    out_group[ok] = assign[ok]

    # -- 3. images with no candidate at all: fallback(i) picks the partner
    for i in np.flatnonzero(assign < 0):
        out_partner[i], out_group[i] = fallback(i), K
    return out_partner, out_group, np.bincount(u_cd, minlength=K)


def each_image_once(rng, pose, room_of, before, after, cells, t_fwd, t_bwd, caps):
    """One action pair per image, as close to the per-cell targets as possible -> partner of each image, its cell
    (len(cells) = outside caps), direction (0 forward, 1 backward), and per cell-direction how many images have a
    partner there."""
    cell_of = np.full(len(before), -1)
    for c, cell in enumerate(cells):
        cell_of[cell[3]] = c
    # -- each image's options: a partner and a cell-direction (forward: the pair in index order; backward: swapped);
    #    an image with no partner inside the caps gets the partner that goes past the caps least
    partner, group, avail = assign_one_each(
        rng, len(pose), np.r_[before, after], np.r_[after, before], np.r_[cell_of * 2, cell_of * 2 + 1],
        np.stack([t_fwd, t_bwd], 1).reshape(-1), lambda i: closest_outside(pose, room_of, i, caps))
    out_cell, out_dir = group // 2, group % 2
    out = group == 2 * len(cells)
    out_dir[out] = (partner[out] < np.flatnonzero(out)).astype(np.int64)
    return partner, out_cell, out_dir, avail


def scene_depths(root, paths, cache):
    """median depth (m) of each image's pixels with geometry, from its depth PNG; cached in the npz `cache`"""
    if os.path.isfile(cache):
        with np.load(cache) as z:
            if z['images'].tolist() == paths:
                return z['median_depth_m']
    with Pool(8) as p:
        depth = np.array(p.map(_median_depth, [os.path.join(root, f'{q}.depth.png') for q in paths], chunksize=256))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, images=np.array(paths), median_depth_m=depth)
    return depth


def _median_depth(path):
    d = np.asarray(Image.open(path))
    v = d[d > 0]
    return np.median(v) / 1000.0 if v.size else 1.0


def seen_estimate(m, Z, fov_h, fov_v):
    """Estimated share of the after image that the before image saw, from the motion m (n, 5) and the before image's
    scene depth Z (m). A turn and a sideways step shift the view horizontally (a step of d at depth Z like a turn of
    atan(d / Z); left adds to left), a look and a height change vertically; a step back by b brings in new edges
    (Z / (Z + b))^2, and a step forward zooms in, keeping the after view inside the before one."""
    yaw, pitch, fwd, lat, up = (m[:, k].astype(np.float64) for k in range(5))
    h = 1 - np.abs(yaw + np.degrees(np.arctan(lat / Z))) / fov_h
    v = 1 - np.abs(pitch + np.degrees(np.arctan(up / Z))) / fov_v
    return np.clip(h, 0, None) * np.clip(v, 0, None) * (Z / (Z + np.maximum(-fwd, 0))) ** 2


def seen_bin(s, edges):
    """bin k holds [edges[k], edges[k + 1]), the last one also edges[-1]; -1 outside"""
    k = np.minimum(np.searchsorted(edges, s, side='right') - 1, len(edges) - 2)
    return np.where((s >= edges[0]) & (s <= edges[-1]), k, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_file')
    ap.add_argument('--seed', type=int, help='overrides the run file')
    ap.add_argument('--magnitude', type=float, help='overrides the run file (pairing: sampled)')
    ap.add_argument('--out', help='output .npz (default: runs/pairs/<run>_seed<S>[_mag<M>].npz)')
    a = ap.parse_args()
    t0 = time.time()
    with open(a.run_file) as f:
        cfg = yaml.safe_load(f)
    pairing = cfg.get('pairing', 'sampled')
    if pairing not in ('sampled', 'each_image_once', 'start_to_move'):
        raise SystemExit(f'unknown pairing {pairing!r}')
    if pairing == 'start_to_move' and (cfg.get('same_image') != 'all' or {'magnitude', 'base_samples', 'seen_share',
                                       'measured', 'kinds', 'backward', 'rotation_bins', 'distance_bins'} & set(cfg)):
        raise SystemExit('pairing: start_to_move takes caps and same_image: all (every image once alone) only')
    if pairing == 'each_image_once' and {'magnitude', 'base_samples', 'same_image'} & set(cfg):
        raise SystemExit('magnitude, base_samples and same_image do not apply with pairing: each_image_once')
    seen_cfg, meas_cfg = cfg.get('seen_share'), cfg.get('measured')
    if seen_cfg is not None and meas_cfg is not None:
        raise SystemExit('use either seen_share or measured, not both')
    rule_cfg = seen_cfg if seen_cfg is not None else meas_cfg
    if rule_cfg is not None:
        if {'backward', 'rotation_bins', 'distance_bins'} & set(cfg):
            raise SystemExit('with seen_share or measured the bins and the direction come from the seen share: drop '
                             'backward, rotation_bins and distance_bins')
    seed = cfg['seed'] if a.seed is None else a.seed
    magnitude = None
    if pairing == 'sampled':
        magnitude = cfg['magnitude'] if a.magnitude is None else a.magnitude
    name = os.path.splitext(os.path.basename(a.run_file))[0]
    tag = f'_seed{seed}' + (f'_mag{magnitude:g}' if magnitude is not None else '')
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.run_file)), 'pairs', f'{name}{tag}.npz')
    rng = np.random.default_rng(seed)
    here = os.path.dirname(os.path.abspath(a.run_file))
    dataset = os.path.join(here, cfg['dataset'])  # an absolute path stays as it is

    exclude = set()
    if cfg.get('exclude_rooms'):
        with open(os.path.join(here, cfg['exclude_rooms'])) as f:
            exclude = set(json.load(f))
    if pairing == 'start_to_move':
        return start_to_move(cfg, rng, dataset, exclude, out, a.run_file, seed, t0)
    paths, pose, room_of = load_images(dataset, exclude)
    if rule_cfg is None:
        rot_edges = np.asarray(cfg['rotation_bins'], np.float64)
        dist_edges = np.asarray(cfg['distance_bins'], np.float64)
        w_rot = np.asarray(cfg.get('rotation_bin_weights', [1] * (len(rot_edges) - 1)), np.float64)
        w_dist = np.asarray(cfg.get('distance_bin_weights', [1] * (len(dist_edges) - 1)), np.float64)
    else:
        rot_edges = dist_edges = None
    before, after, kind, rbin, dbin = pool(pose, room_of, cfg['caps'], rot_edges, dist_edges)

    cells = []  # (name, group, weight inside the group, pair or candidate indices)
    if rule_cfg is None:
        outside =(((kind != 1) & (rbin < 0)) | ((kind != 0) & (dbin < 0))).sum()
        if outside:
            raise SystemExit(f'{outside:,} pairs inside the caps fall outside the bins (rotation bins end at '
                             f'{rot_edges[-1]:g} deg, distance bins at {dist_edges[-1]:g} m): extend the bins to the caps')
        # -- cells: single movements as pure rotation by rotation bin and pure translation by distance bin, mixed by
        #    both
        for k in range(len(w_rot)):
            cells.append((f'single rotation {rot_edges[k]:g}-{rot_edges[k + 1]:g} deg', 'single rotation', w_rot[k],
                          np.flatnonzero((kind == 0) & (rbin == k))))
        for k in range(len(w_dist)):
            cells.append((f'single translation {dist_edges[k]:g}-{dist_edges[k + 1]:g} m', 'single translation',
                          w_dist[k], np.flatnonzero((kind == 1) & (dbin == k))))
        for k in range(len(w_rot)):
            for m in range(len(w_dist)):
                cells.append((f'mixed {rot_edges[k]:g}-{rot_edges[k + 1]:g} deg, {dist_edges[m]:g}-'
                              f'{dist_edges[m + 1]:g} m', 'mixed', w_rot[k] * w_dist[m],
                              np.flatnonzero((kind == 2) & (rbin == k) & (dbin == m))))
    else:
        # -- candidates: both orders of every pair inside the caps whose estimated seen share is in the seen bins;
        #    cells: single rotation / single translation / mixed by seen bin
        K0 = json.load(open(os.path.join(dataset, paths[0] + '.json')))['K']  # one camera for the whole dataset
        fov_h = 2 * np.degrees(np.arctan(K0[0][2] / K0[0][0]))
        fov_v = 2 * np.degrees(np.arctan(K0[1][2] / K0[1][1]))
        depth = scene_depths(dataset, paths, os.path.join(os.path.dirname(os.path.abspath(out)), 'scene_depth_m.npz'))
        s_edges = np.asarray(rule_cfg['bins'], np.float64)
        w_seen = np.asarray(rule_cfg.get('bin_weights', [1] * (len(s_edges) - 1)), np.float64)
        if seen_cfg is not None:
            c_img, c_par, c_kind = np.r_[before, after], np.r_[after, before], np.r_[kind, kind]
            c_seen = seen_estimate(motion(pose, c_img, c_par), depth[c_img], fov_h, fov_v)
            keep = seen_bin(c_seen, s_edges) >= 0
        else:
            # -- measured (measure_pairs.py): keep an ordered pair if seen >= keep_if_seen, or seen >= or_if_seen
            #    with new objects covering at most and_new_objects_at_most of the after image; inside the caps
            mz = np.load(os.path.join(here, meas_cfg['file']))
            if mz['images'].tolist() != paths:
                raise SystemExit(f'{meas_cfg["file"]} was measured on another image list: run measure_pairs.py again')
            m_img, m_par = mz['before'].astype(np.int64), mz['after'].astype(np.int64)
            m_seen, m_new = mz['seen'].astype(np.float64), mz['new_object_area'].astype(np.float64)
            floor = min(meas_cfg['keep_if_seen'], meas_cfg['or_if_seen'])
            if s_edges[0] > floor:
                raise SystemExit(f'the bins start at {s_edges[0]:g} but the rule keeps pairs from {floor:g}: '
                                 f'start the bins at {floor:g}')
            d = pose[m_par] - pose[m_img]
            turn, look, dist = turn_look_dist(d)
            caps = cfg['caps']
            m_kind = np.where((d[:, :3] == 0).all(1), 0, np.where((turn == 0) & (look == 0), 1, 2))
            passes = (m_seen >= meas_cfg['keep_if_seen']) | (
                (m_seen >= meas_cfg['or_if_seen']) & (m_new <= meas_cfg['and_new_objects_at_most']))
            in_caps = ((turn <= caps.get('turn_deg', 180)) & (look <= caps.get('look_deg', 180))
                       & (turn + look <= caps.get('rotation_deg', 360)) & (dist <= caps.get('distance_m', np.inf) + 1e-9))
            c_img, c_par, c_kind, c_seen = m_img, m_par, m_kind, m_seen
            keep = passes & in_caps & (seen_bin(m_seen, s_edges) >= 0)
        c_bin = seen_bin(c_seen, s_edges)
        c_img, c_par, c_kind, c_seen, c_bin = c_img[keep], c_par[keep], c_kind[keep], c_seen[keep], c_bin[keep]
        for g, gname in enumerate(['single rotation', 'single translation', 'mixed']):
            for k in range(len(w_seen)):
                cells.append((f'{gname}, seen {s_edges[k]:g}-{s_edges[k + 1]:g}', gname, w_seen[k],
                              np.flatnonzero((c_kind == g) & (c_bin == k))))

    if pairing == 'sampled':
        n_total = int(round(magnitude * cfg['base_samples']))
        n_same, n_pairs = split_count(n_total, [cfg['same_image'], 1 - cfg['same_image']])
    else:
        n_same = n_pairs = len(paths)
        n_total = n_same + n_pairs
    n_group, n_cell, n_fwd, n_bwd = cell_targets(cfg, cells, int(n_pairs))
    print(f'{name}: {pairing}, seed {seed}' + (f', magnitude {magnitude:g}' if magnitude is not None else '')
          + f' -> {n_total:,} examples; {len(paths):,} images, {len(before):,} pairs inside the caps')

    if pairing == 'sampled':
        # -- the table, and whether every cell has enough pairs (each pair once per direction, each image once);
        #    with a filter every candidate is already one direction of a pair
        directions = 1 if rule_cfg is not None else int(cfg['backward'] < 1) + int(cfg['backward'] > 0)
        report = []
        for c, (cname, _, _, items) in enumerate(cells):
            report.append({'cell': cname, 'pairs': len(items), 'available': len(items) * directions,
                           'examples': int(n_cell[c]), 'forward': int(n_fwd[c]), 'backward': int(n_bwd[c]),
                           'needs': int(max(n_fwd[c], n_bwd[c]))})
        report.append({'cell': 'same image', 'pairs': len(paths), 'available': len(paths), 'examples': int(n_same),
                       'forward': None, 'backward': None, 'needs': int(n_same)})  # no direction
        for r in report:
            r['used'] = round(r['needs'] / r['pairs'], 4) if r['pairs'] else 0.0
        max_magnitude = min(magnitude * r['pairs'] / r['needs'] for r in report if r['needs'])
        short = [r['cell'] for r in report if r['needs'] > r['pairs']]
        print(f'  same image {n_same:,} ({n_same / n_total:.1%}); pairs {n_pairs:,}: single '
              f'{n_group["single rotation"] + n_group["single translation"]:,}, mixed {n_group["mixed"]:,}')
        print(f'  {"cell":44s} {"pairs":>9s} {"available":>9s} {"examples":>9s} {"fwd":>8s} {"bwd":>8s} {"used":>6s}')
        for r in report:
            fwd, bwd = ('-', '-') if r['forward'] is None else (f'{r["forward"]:,d}', f'{r["backward"]:,d}')
            print(f'  {r["cell"]:44s} {r["pairs"]:9,d} {r["available"]:9,d} {r["examples"]:9,d} {fwd:>8s} {bwd:>8s} '
                  f'{r["used"]:6.0%}')
        print(f'  largest magnitude with every example different: about {max_magnitude:.2f}')
        if short:
            raise SystemExit(f'not enough pairs for: {", ".join(short)}. Nothing written.')

        # -- draw without replacement: forward and backward separately in every cell, same-image examples from all
        ex_b, ex_a, ex_cell = [], [], []
        src_b, src_a = (c_img, c_par) if rule_cfg is not None else (before, after)  # a cell's items index these
        for c, (_, _, _, items) in enumerate(cells):
            f = rng.choice(items, report[c]['forward'], replace=False)
            b = rng.choice(items, report[c]['backward'], replace=False)
            ex_b += [src_b[f], src_a[b]]
            ex_a += [src_a[f], src_b[b]]
            ex_cell += [np.full(len(f) + len(b), c)]
        same = rng.choice(len(paths), n_same, replace=False)
        cell_names = [c[0] for c in cells] + ['same image']
        summary = {'max_magnitude': round(max_magnitude, 2)}
        if rule_cfg is not None:
            pb, pa = np.concatenate(ex_b), np.concatenate(ex_a)
            summary.update({'pair_as_stored': int((pb < pa).sum()), 'pair_swapped': int((pb > pa).sum()),
                            'candidates': len(c_img)})
            print(f'  pair order: as stored {summary["pair_as_stored"]:,} / swapped {summary["pair_swapped"]:,} '
                  f'(follows the {"estimated" if seen_cfg is not None else "measured"} seen share)')
    elif rule_cfg is not None:
        # -- one candidate per image as the before image; an image with none gets, among its partners inside the caps,
        #    the one with the highest (measured, else estimated) seen share. Staying inside the caps keeps the scaled
        #    motion near [-1, 1]; every image has a partner within 1 m (its anchor's start or moves).
        def best_seen(i):
            if meas_cfg is not None:
                js = np.flatnonzero((m_img == i) & in_caps)
                if len(js):
                    return m_par[js[np.argmax(m_seen[js])]]
            js = np.flatnonzero((room_of == room_of[i]) & (np.arange(len(paths)) != i))
            near = np.sqrt(((pose[js, :3] - pose[i, :3]) ** 2).sum(1)) / 100.0 <= cfg['caps'].get('distance_m', np.inf) + 1e-9
            js = js[near] if near.any() else js
            return js[np.argmax(seen_estimate(motion(pose, np.full(len(js), i), js), depth[i], fov_h, fov_v))]
        cell_of = np.full(len(c_img), -1)
        for c, cell in enumerate(cells):
            cell_of[cell[3]] = c
        partner, got_cell, avail = assign_one_each(rng, len(paths), c_img, c_par, cell_of, n_cell, best_seen)
        images = np.arange(len(paths))
        ex_b, ex_a, ex_cell = [images], [partner], [got_cell]
        same = images
        fallback = 'below the seen floor (best partner)' if seen_cfg is not None else 'no pair passing the rule (best partner)'
        cell_names = [c[0] for c in cells] + [fallback, 'same image']
        got = np.bincount(got_cell, minlength=len(cells) + 1)
        if seen_cfg is not None:
            seen_got = seen_estimate(motion(pose, images, partner), depth, fov_h, fov_v)
        else:  # measured seen share of each chosen pair, NaN where the pair was not measured
            key = m_img * len(paths) + m_par
            srt = np.argsort(key)
            pos = np.clip(np.searchsorted(key[srt], images * len(paths) + partner), 0, len(key) - 1)
            seen_got = np.where(key[srt][pos] == images * len(paths) + partner, m_seen[srt][pos], np.nan)
        report = [{'cell': cells[c][0], 'target': int(n_cell[c]), 'got': int(got[c]), 'candidates': len(cells[c][3]),
                   'images_with_candidate': int(avail[c])} for c in range(len(cells))]
        report.append({'cell': cell_names[-2], 'target': 0, 'got': int(got[-1]), 'candidates': 0,
                       'images_with_candidate': 0})
        group = np.array([['single rotation', 'single translation', 'mixed'].index(c[1]) for c in cells] + [3])
        got_group = np.bincount(group[got_cell], minlength=4)
        below = got_cell == len(cells)
        summary = {'single_rotation': int(got_group[0]), 'single_translation': int(got_group[1]),
                   'mixed': int(got_group[2]), 'below_floor': int(got_group[3]),
                   'below_floor_seen_median': round(float(np.nanmedian(seen_got[below])), 3) if below.any() else None,
                   'pair_as_stored': int((images < partner).sum()), 'pair_swapped': int((images > partner).sum()),
                   'candidates': len(c_img), 'field_of_view_deg': [round(fov_h, 2), round(fov_v, 2)],
                   'off_target': int(sum(abs(r['got'] - r['target']) for r in report)) // 2}
        print(f'  same image {n_same:,}; action pairs {n_pairs:,}, one per image as the before image; '
              f'{len(c_img):,} ordered candidates with an {"estimated" if seen_cfg is not None else "measured"} '
              f'seen share of {s_edges[0]:g}-{s_edges[-1]:g}' + ('' if seen_cfg is not None else ' passing the rule'))
        print(f'  pairs got (target): single rotation {got_group[0]:,} ({n_group["single rotation"]:,}), single '
              f'translation {got_group[1]:,} ({n_group["single translation"]:,}), mixed {got_group[2]:,} '
              f'({n_group["mixed"]:,}), below the floor {got_group[3]:,} (0); order as stored '
              f'{summary["pair_as_stored"]:,} / swapped {summary["pair_swapped"]:,}; '
              f'{summary["off_target"]:,} pairs not in their target cell')
        print(f'  {"cell":44s} {"target":>7s} {"got":>7s} {"candidates":>11s} {"images w/ one":>14s}')
        for r in report:
            print(f'  {r["cell"]:44s} {r["target"]:7,d} {r["got"]:7,d} {r["candidates"]:11,d} '
                  f'{r["images_with_candidate"]:14,d}')
        if below.any() and np.isfinite(seen_got[below]).any():
            print(f'  {fallback}: {"estimated" if seen_cfg is not None else "measured"} seen share median '
                  f'{np.nanmedian(seen_got[below]):.2f}, max {np.nanmax(seen_got[below]):.2f}')
    else:
        partner, got_cell, got_dir, avail = each_image_once(rng, pose, room_of, before, after, cells, n_fwd, n_bwd,
                                                            cfg['caps'])
        images = np.arange(len(paths))
        ex_b, ex_a, ex_cell = [images], [partner], [got_cell]
        same = images
        cell_names = [c[0] for c in cells] + ['outside caps', 'same image']
        got_f = np.bincount(got_cell[got_dir == 0], minlength=len(cells) + 1)
        got_b = np.bincount(got_cell[got_dir == 1], minlength=len(cells) + 1)
        report = [{'cell': cells[c][0], 'target': int(n_cell[c]), 'got': int(got_f[c] + got_b[c]),
                   'target_forward': int(n_fwd[c]), 'forward': int(got_f[c]), 'target_backward': int(n_bwd[c]),
                   'backward': int(got_b[c]), 'images_with_partner_forward': int(avail[2 * c]),
                   'images_with_partner_backward': int(avail[2 * c + 1])} for c in range(len(cells))]
        report.append({'cell': 'outside caps', 'target': 0, 'got': int(got_f[-1] + got_b[-1]), 'target_forward': 0,
                       'forward': int(got_f[-1]), 'target_backward': 0, 'backward': int(got_b[-1])})
        group = np.array([['single rotation', 'single translation', 'mixed'].index(c[1]) for c in cells] + [3])
        got_group = np.bincount(group[got_cell], minlength=4)
        summary = {'single_rotation': int(got_group[0]), 'single_translation': int(got_group[1]),
                   'mixed': int(got_group[2]), 'outside_caps': int(got_group[3]), 'backward': int((got_dir == 1).sum()),
                   'off_target': int(sum(abs(r['got'] - r['target']) for r in report)) // 2}
        print(f'  same image {n_same:,}; action pairs {n_pairs:,}, one per image as the before image')
        print(f'  pairs got (target): single rotation {got_group[0]:,} ({n_group["single rotation"]:,}), single '
              f'translation {got_group[1]:,} ({n_group["single translation"]:,}), mixed {got_group[2]:,} '
              f'({n_group["mixed"]:,}), outside caps {got_group[3]:,} (0); backward {summary["backward"]:,} '
              f'({int(n_bwd.sum()):,}); {summary["off_target"]:,} pairs not in their target cell')
        print(f'  {"cell":44s} {"target":>7s} {"got":>7s} {"fwd":>13s} {"bwd":>13s} {"images w/ partner":>18s}')
        for r in report:
            avail_s = (f'{r["images_with_partner_forward"]:,}/{r["images_with_partner_backward"]:,}'
                       if 'images_with_partner_forward' in r else '-')
            print(f'  {r["cell"]:44s} {r["target"]:7,d} {r["got"]:7,d} {r["forward"]:6,d}/{r["target_forward"]:<6,d} '
                  f'{r["backward"]:6,d}/{r["target_backward"]:<6,d} {avail_s:>18s}')

    ex_b.append(same)
    ex_a.append(same)
    ex_cell.append(np.full(len(same), len(cell_names) - 1))
    shuffle = rng.permutation(n_total)
    ex_b = np.concatenate(ex_b)[shuffle].astype(np.int32)
    ex_a = np.concatenate(ex_a)[shuffle].astype(np.int32)
    ex_cell = np.concatenate(ex_cell)[shuffle].astype(np.uint16)
    action = motion(pose, ex_b, ex_a)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    settings = dict(cfg, pairing=pairing, seed=seed, run_file=os.path.abspath(a.run_file))
    if magnitude is not None:
        settings['magnitude'] = magnitude
    np.savez(out, images=np.array(paths), before=ex_b, after=ex_a, action=action, cell=ex_cell,
             cell_names=np.array(cell_names), action_keys=np.array(ACTION_KEYS), settings=json.dumps(settings))
    summary.update({'examples': n_total, 'same_image': int(n_same), 'pair_examples': int(n_pairs),
                    'images': len(paths), 'pairs_in_caps': len(before), 'seconds': round(time.time() - t0, 1)})
    if pairing == 'sampled':
        summary.update({'single': int(n_group['single rotation'] + n_group['single translation']),
                        'mixed': int(n_group['mixed']), 'backward': int(n_bwd.sum())})
    with open(os.path.splitext(out)[0] + '.json', 'w') as f:
        json.dump({'settings': settings, 'summary': summary, 'cells': report}, f, indent=1)
    print(f'wrote {out} ({summary["seconds"]} s)')


if __name__ == '__main__':
    main()
