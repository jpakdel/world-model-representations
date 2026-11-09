"""Foothold pairs with k as each surface's new / seen ratio in the after image (owner's request, 2026-11-08), no motion
caps, binned by k from 1 to 10.

The owner's meaning of the surface rule: for each wall / floor / ceiling face of the after (target) image,
    new part (its after-image pixels the before image did not see, "red")
        <= k x seen part (its after-image pixels the before image did see, "green").
So a face passes at k iff its seen share s >= 1 / (1 + k) (k = 3: 25% seen; k = 4: 20%, the objects' threshold), and
a face the before image never saw fails at any k. foothold_pairs.py instead compared the new part with the before
image's share of the same PLANE anywhere in the image (not the same patch), which let far pairs pass on the floor.
Everything else is unchanged: objects and outside need 20% seen, things under 1% of the target are not judged, and up
to 5% of the target may lack a foothold (the failing things' whole target share). No caps and no rule 1, as in
perfect 26 / 52. needed_k_seen is the smallest k at which a pair passes.

Re-measures all 4,315,552 ordered same-room pairs of runs/pairs/foothold_all_measurements.npz with foothold_pairs.py's
own functions (things, seen_mask, load_image), and checks that the old plane-based needed k comes out the same.
Every judged thing of every pair is stored (kind, target share, seen share, before-image plane share), so any later
change to the k definition needs no new measurement.

Outputs, in runs/pairs/:
- foothold_seenk_measurements.npz: per pair before, after, action, cell, rule1, seen, needed_k_plane (old definition),
  needed_k_seen (objects 20%), needed_k_seen_obj10, needed_k_seen_noobj; per thing (rows thing_start[i] to
  thing_start[i + 1] belong to pair i) thing_kind (1 surface, 2 object, 3 outside), thing_share, thing_seen,
  thing_ctx (surfaces: the before image's share of the same plane; else nan).
- foothold_seenk_k1to10.npz: the pairs with needed_k_seen <= 10, k_bin = 1 for k <= 1, else ceil(k).
- foothold_seenk_k1to10.json: the report, with pairs per k bin by angle (|turn| + |look|) and by distance.
CPU only.
Usage: python foothold_seen_k.py [--workers 12] [--rooms N (only the first N rooms, a quick test; writes *_test files)]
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
ANGLE = ([0, 30, 60, 90, 120, 180, np.inf], ['0 (step only)', 'up to 30°', '30–60°', '60–90°', '90–120°', '120–180°',
                                              'over 180°'], 0.0)
DIST = ([0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, np.inf],
        ['0 (turn/look only)', 'up to 0.5 m', '0.5–1 m', '1–2 m', '2–3 m', '3–4 m', '4–6 m', '6–8 m', '8–12 m',
         '12–16 m', '16–24 m', '24–32 m', '32–64 m', 'over 64 m'], 0.015)


def ratio_seen(x):
    """a surface thing's new / seen part in the after image (0 if all seen, inf if none seen)"""
    s = x[3]
    return 0.0 if s >= 1 else (np.inf if s <= 0 else (1 - s) / s)


def needed_k_seen(th, allowance, object_seen=None, objects=True):
    """foothold_pairs.needed_k with the face ratio new / seen instead of new / the before image's plane share"""
    if not objects:
        cum = 0.0
    elif object_seen is None:
        cum = sum(x[2] for x in th if x[0] != 1 and not x[5])
    else:
        cum = sum(x[2] for x in th if x[0] != 1 and x[3] < object_seen)
    if cum > allowance:
        return np.inf
    for r, area in sorted(((ratio_seen(x), x[2]) for x in th if x[0] == 1), reverse=True):
        if r == 0:
            break
        if cum + area <= allowance:  # this face may fail: the allowance still covers it
            cum += area
            continue
        return r
    return 0.0


def job(args):
    root, paths, pairs, cfg = args
    cache = {}
    get = lambda i: cache[i] if i in cache else cache.setdefault(i, fp.load_image(os.path.join(root, paths[i]), cfg))
    al = cfg['max_no_foothold']
    rows = np.zeros((len(pairs), 5))
    n = np.zeros(len(pairs), np.int32)
    things = []
    for j, (b, a) in enumerate(pairs):
        th, seen = fp.things(get(b), get(a), cfg)
        rows[j] = [seen, fp.needed_k(th, al), needed_k_seen(th, al), needed_k_seen(th, al, object_seen=0.1),
                   needed_k_seen(th, al, objects=False)]
        n[j] = len(th)
        things += [(x[0], x[2], x[3], x[4]) for x in th]
    t = np.array(things, np.float64).reshape(-1, 4)
    return rows, n, t[:, 0].astype(np.uint8), t[:, 1].astype(np.float32), t[:, 2].astype(np.float32), \
        t[:, 3].astype(np.float32)


def table(kb, x, spec):
    edges, labels, zero = spec
    out = []
    for i, lab in enumerate(labels):
        sel = (x <= zero) if i == 0 else ((x > max(edges[i - 1], zero)) & (x <= edges[i]))
        out.append([lab] + [int(((kb == K) & sel).sum()) for K in range(1, 11)])
    assert sum(sum(r[1:]) for r in out) == len(kb)
    return out


def md(rows, head):
    lines = ['| ' + ' | '.join([head] + [f'k {K}' for K in range(1, 11)]) + ' |', '|' + '---|' * 11]
    return '\n'.join(lines + ['| ' + ' | '.join([r[0]] + [f'{v:,}' for v in r[1:]]) + ' |' for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--rooms', type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(os.path.join(PAIRS, 'foothold_all_measurements.npz'))
    settings = json.loads(str(z['settings']))
    cfg = {k: settings[k] for k in fp.DEFAULTS}
    assert cfg == fp.DEFAULTS
    paths, pose, room_of = mrp.load_images(settings['dataset'], set(json.load(open(settings['exclude_rooms']))))
    assert [str(p) for p in paths] == [str(p) for p in z['images']]
    B, A, M, R1, cell, old_k = z['before'], z['after'], z['action'], z['rule1'], z['cell'], z['needed_k']
    if a.rooms:
        keep = np.isin(room_of[B], np.unique(room_of[B])[:a.rooms])
        B, A, M, R1, cell, old_k = B[keep], A[keep], M[keep], R1[keep], cell[keep], old_k[keep]
    order = np.argsort(room_of[B], kind='stable')
    cuts = np.r_[np.flatnonzero(np.r_[True, np.diff(room_of[B[order]]) != 0]), len(order)]
    jobs = [(settings['dataset'], paths, list(zip(B[order[lo:hi]], A[order[lo:hi]])), cfg)
            for lo, hi in zip(cuts[:-1], cuts[1:])]
    print(f'{len(B):,} same-room pairs in {len(jobs)} rooms, {a.workers} workers', flush=True)
    rows = np.zeros((len(B), 5))
    n = np.zeros(len(B), np.int32)
    parts = [None] * len(jobs)
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(job, jobs)):
            idx = order[cuts[k]:cuts[k + 1]]
            rows[idx], n[idx] = r[0], r[1]
            parts[k] = r[2:]
            if k % 10 == 0 or k == len(jobs) - 1:
                print(f'  room {k + 1} / {len(jobs)}: {cuts[k + 1]:,} / {len(B):,} pairs, {time.time() - t0:.0f} s',
                      flush=True)
    # -- things back in pair order: job k holds pairs order[cuts[k]:cuts[k+1]] in that order
    start_sorted = np.r_[0, np.cumsum(n[order])].astype(np.int64)
    cat = [np.concatenate([p[i] for p in parts]) for i in range(4)]
    t_start = np.r_[0, np.cumsum(n)].astype(np.int64)
    inv = np.argsort(order, kind='stable')  # pair i is at position inv[i] of the room-sorted order
    perm = np.repeat(start_sorted[inv] - t_start[:-1], n) + np.arange(t_start[-1])
    t_kind, t_share, t_seen, t_ctx = (c[perm] for c in cat)
    assert len(t_kind) == t_start[-1]

    # -- the re-measured plane-based k must match the stored one
    same = np.isclose(rows[:, 1], old_k, rtol=1e-6, atol=1e-9) | (np.isinf(rows[:, 1]) & np.isinf(old_k))
    mismatch = int((~same).sum())
    print(f'old (plane) needed k re-measured: {mismatch:,} of {len(B):,} pairs differ', flush=True)
    assert mismatch <= max(5, len(B) // 100000), 'the re-measurement does not reproduce foothold_all_measurements'

    tag = '_test' if a.rooms else ''
    k = rows[:, 2]
    rot = np.abs(M[:, 0]) + np.abs(M[:, 1])
    dist = np.sqrt((M[:, 2:].astype(np.float64) ** 2).sum(1))
    new_settings = dict(settings, k='needed_k_seen: per surface face, new part <= k x seen part (both in the after '
                        'image); objects / outside 20% seen; no caps, no rule 1')
    np.savez(os.path.join(PAIRS, f'foothold_seenk{tag}_measurements.npz'), images=np.array(paths), before=B, after=A,
             action=M, cell=cell, cell_names=np.array(fp.CELLS), rule1=R1, seen=rows[:, 0].astype(np.float32),
             needed_k_plane=rows[:, 1], needed_k_seen=k, needed_k_seen_obj10=rows[:, 3],
             needed_k_seen_noobj=rows[:, 4], thing_start=t_start, thing_kind=t_kind, thing_share=t_share,
             thing_seen=t_seen, thing_ctx=t_ctx, settings=json.dumps(new_settings))

    sel = np.flatnonzero(k <= 10)
    kb = np.where(k[sel] <= 1, 1, np.ceil(k[sel])).astype(np.uint8)
    out = os.path.join(PAIRS, f'foothold_seenk_k1to10{tag}')
    np.savez(out + '.npz', images=np.array(paths), before=B[sel], after=A[sel], action=M[sel], cell=cell[sel],
             cell_names=np.array(fp.CELLS), action_keys=np.array(mrp.ACTION_KEYS), needed_k=k[sel],
             needed_k_plane=rows[sel, 1], needed_k_seen_noobj=rows[sel, 4], seen=rows[sel, 0].astype(np.float32),
             rule1=R1[sel], rotation_deg=rot[sel].astype(np.float32), distance_m=dist[sel].astype(np.float32),
             k_bin=kb, settings=json.dumps(dict(new_settings, k_bin='1 for k <= 1, else ceil(k)')))
    ta, td = table(kb, rot[sel], ANGLE), table(kb, dist[sel], DIST)
    bins = [{'k_bin': K, 'pairs': int((kb == K).sum()), 'pairs_k_le_K': int((kb <= K).sum()),
             'contexts_k_le_K': int(len(np.unique(B[sel][kb <= K]))),
             'plane_k_le_K_same_pairs': int((rows[sel, 1][kb <= K] <= K).sum())} for K in range(1, 11)]
    report = {'settings': new_settings, 'pairs': int(len(B)), 'plane_k_mismatch': mismatch,
              'k_inf': int(np.isinf(k).sum()), 'k_over_10': int((np.isfinite(k) & (k > 10)).sum()),
              'pairs_k_le_10': int(len(sel)), 'bins': bins,
              'by_angle': ta, 'by_distance': td,
              'old_plane_k_le_3': int((rows[:, 1] <= 3).sum()), 'new_seen_k_le_3': int((k <= 3).sum()),
              'seconds': round(time.time() - t0, 1)}
    with open(out + '.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({x: y for x, y in report.items() if x not in ('settings', 'by_angle', 'by_distance')}, indent=1))
    print(md(ta, 'Angle'))
    print(md(td, 'Distance'))
    print(f'wrote {out}.npz, {out}.json and foothold_seenk{tag}_measurements.npz')


if __name__ == '__main__':
    main()
