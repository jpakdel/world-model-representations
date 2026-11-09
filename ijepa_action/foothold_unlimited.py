"""Foothold pairs with no motion caps, binned by needed k from 1 to 10 (owner's request, 2026-11-07: "a list of pairs
that have unlimited motion/angle change, so long as k=3 for that one surface ratio test ... bin them by k from k=1 to
k=10").

k is the foothold needed k exactly as in perfect 26 / 52 (make_perfect_sets.py): the smallest face_k at which the pair
passes the surface rule (each wall / floor / ceiling face's new part <= k x its part in the context), with objects and
outside judged at 20% seen and up to 5% of the target allowed without a foothold. No caps and no rule 1, as in
perfect 26 / 52.

Candidates: every ordered pair of clean training images in one room (test rooms excluded), with no distance or
rotation cap: 4,315,552 pairs. The 1,944,934 inside |turn| + |look| <= 180 deg and 2 m are already measured in
runs/pairs/foothold_rot180_dist2_measurements.npz (same code and settings); this measures only the rest with
foothold_pairs.py's own functions and merges the two.

Outputs, in runs/pairs/:
- foothold_all_measurements.npz: every same-room pair with the columns of foothold_pairs.py's *_measurements.npz.
- foothold_unlimited_k1to10.npz: the pairs with needed k <= 10, with k_bin = 1 for k <= 1, else ceil(k) (bin K holds
  K-1 < k <= K). The pairs that pass at k = K are bins 1..K. Columns: images, before, after, action, cell, cell_names,
  action_keys, needed_k, needed_k_obj10, needed_k_noobj, rule1, rotation_deg, distance_m, k_bin, settings.
- foothold_unlimited_k1to10.json: the report, per bin and cumulative.
CPU only.
Usage: python foothold_unlimited.py [--workers 10] [--chunk 40000] [--limit N (a quick test; writes *_test files)]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import foothold_pairs as fp
import make_run_pairs as mrp

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.join(HERE, 'runs', 'pairs')
OLD = os.path.join(PAIRS, 'foothold_rot180_dist2_measurements.npz')
COLS = ('seen', 'no_foothold', 'no_foothold_surface', 'no_foothold_object', 'no_foothold_outside', 'worst_kind',
        'worst_area', 'needed_k', 'needed_k_obj10', 'needed_k_noobj')  # = measure()'s 10 columns, in order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--chunk', type=int, default=40000, help='pairs per job; big rooms are split')
    ap.add_argument('--limit', type=int, default=None, help='measure only the first N new pairs (a quick test)')
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(OLD)
    settings = json.loads(str(z['settings']))
    cfg = {k: settings[k] for k in fp.DEFAULTS}
    assert cfg == fp.DEFAULTS, f'the old measurement used other settings: {cfg}'
    paths, pose, room_of = mrp.load_images(settings['dataset'], set(json.load(open(settings['exclude_rooms']))))
    assert [str(p) for p in paths] == [str(p) for p in z['images']]
    N = len(paths)

    # -- every same-room pair; the old file must hold exactly those inside 180 deg / 2 m
    b, af, m = fp.candidates(pose, room_of, np.inf, np.inf)
    rot = np.abs(m[:, 0]) + np.abs(m[:, 1])
    dist = np.sqrt((m[:, 2:].astype(np.float64) ** 2).sum(1))
    inside = (rot <= settings['rotation_deg']) & (dist <= settings['distance_m'] + 0.015)
    key = lambda x, y: x.astype(np.int64) * N + y
    assert np.array_equal(np.sort(key(b[inside], af[inside])), np.sort(key(z['before'], z['after']))), \
        'the old measurement is not exactly the pairs inside its caps'
    b, af, m = b[~inside], af[~inside], m[~inside]
    if a.limit:
        b, af, m = b[:a.limit], af[:a.limit], m[:a.limit]
    print(f'{N:,} images; {int(inside.sum()):,} pairs already measured; measuring {len(b):,} more '
          f'(over {settings["rotation_deg"]:g} deg or {settings["distance_m"]:g} m)', flush=True)

    # -- measure the new pairs: one job per room, big rooms split into chunks
    order = np.argsort(room_of[b], kind='stable')
    b, af, m = b[order], af[order], m[order]
    cuts = np.flatnonzero(np.r_[True, np.diff(room_of[b]) != 0])
    edges = sorted(set(np.r_[np.concatenate([np.arange(c, e, a.chunk) for c, e in zip(cuts, np.r_[cuts[1:], len(b)])]),
                             len(b)].tolist()))
    jobs = [(settings['dataset'], paths, list(zip(b[lo:hi], af[lo:hi])), cfg) for lo, hi in zip(edges[:-1], edges[1:])]
    rows = np.zeros((len(b), 10))
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(fp.measure_room, jobs)):
            rows[edges[k]:edges[k + 1]] = r
            if k % 10 == 0 or k == len(jobs) - 1:
                print(f'  job {k + 1} / {len(jobs)}: {edges[k + 1]:,} / {len(b):,} pairs, {time.time() - t0:.0f} s',
                      flush=True)
    neutral = (pose[:, 4] >= fp.NEUTRAL_PITCH[0]) & (pose[:, 4] <= fp.NEUTRAL_PITCH[1])

    # -- merge with the old measurement
    B = np.r_[z['before'], b].astype(np.int32)
    A = np.r_[z['after'], af].astype(np.int32)
    M = np.r_[z['action'], m]
    R1 = np.r_[z['rule1'], neutral[b] | neutral[af]]
    C = {c: np.r_[z[c].astype(np.float64), rows[:, i]] for i, c in enumerate(COLS)}
    assert np.array_equal(z['rule1'], neutral[z['before']] | neutral[z['after']])
    cell = fp.cell_of(M)
    passed = R1 & (C['no_foothold'] <= cfg['max_no_foothold'])
    rot = np.abs(M[:, 0]) + np.abs(M[:, 1])
    dist = np.sqrt((M[:, 2:].astype(np.float64) ** 2).sum(1))
    tag = '_test' if a.limit else ''
    all_settings = dict(settings, distance_m=None, rotation_deg=None, caps=None,
                        note='every same-room pair, no caps; pairs inside 180 deg / 2 m from foothold_rot180_dist2')
    out = os.path.join(PAIRS, f'foothold_all{tag}_measurements.npz')
    np.savez(out, images=np.array(paths), before=B, after=A, action=M, cell=cell, cell_names=np.array(fp.CELLS),
             rule1=R1, passed=passed, settings=json.dumps(all_settings),
             **{c: (C[c].astype(np.uint8) if c == 'worst_kind' else C[c] if c.startswith('needed_k')
                    else C[c].astype(np.float32)) for c in COLS})
    print(f'wrote {out}: {len(B):,} pairs', flush=True)

    # -- the k bins
    k = C['needed_k']
    sel = np.flatnonzero(k <= 10)
    kbin = np.where(k[sel] <= 1, 1, np.ceil(k[sel])).astype(np.uint8)
    assert kbin.min() >= 1 and kbin.max() <= 10
    bin_settings = dict(all_settings, k='needed_k (objects / outside at 20% seen), no caps, no rule 1',
                        k_bin='1 for k <= 1, else ceil(k); bin K holds K-1 < k <= K')
    out2 = os.path.join(PAIRS, f'foothold_unlimited_k1to10{tag}')
    np.savez(out2 + '.npz', images=np.array(paths), before=B[sel], after=A[sel], action=M[sel], cell=cell[sel],
             cell_names=np.array(fp.CELLS), action_keys=np.array(mrp.ACTION_KEYS), needed_k=k[sel],
             needed_k_obj10=C['needed_k_obj10'][sel], needed_k_noobj=C['needed_k_noobj'][sel], rule1=R1[sel],
             rotation_deg=rot[sel].astype(np.float32), distance_m=dist[sel].astype(np.float32), k_bin=kbin,
             settings=json.dumps(bin_settings))
    bins = []
    for K in range(1, 11):
        inb = sel[kbin == K]
        cum = sel[kbin <= K]
        bins.append({'k_bin': K, 'range': '0-1' if K == 1 else f'{K - 1}-{K}', 'pairs': int(len(inb)),
                     'pairs_k_le_K': int(len(cum)), 'contexts_k_le_K': int(len(np.unique(B[cum]))),
                     'targets_k_le_K': int(len(np.unique(A[cum]))),
                     'beyond_180deg_or_2m': int(((rot[inb] > 180) | (dist[inb] > 2.015)).sum()),
                     'median_rotation_deg': round(float(np.median(rot[inb])), 1) if len(inb) else None,
                     'median_distance_m': round(float(np.median(dist[inb])), 2) if len(inb) else None,
                     'by_cell': {c: int((cell[inb] == i).sum()) for i, c in enumerate(fp.CELLS)}})
    report = {'settings': bin_settings, 'same_room_pairs': int(len(B)), 'newly_measured': int(len(b)),
              'k_inf': int(np.isinf(k).sum()), 'k_over_10': int((np.isfinite(k) & (k > 10)).sum()),
              'pairs_k_le_10': int(len(sel)), 'bins': bins, 'seconds': round(time.time() - t0, 1)}
    with open(out2 + '.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({x: y for x, y in report.items() if x != 'settings'}, indent=1))
    print(f'wrote {out2}.npz, {out2}.json')


if __name__ == '__main__':
    main()
