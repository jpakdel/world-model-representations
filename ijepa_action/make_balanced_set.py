"""A pair set with a more balanced spread of viewing angles and distances (owner's request, 2026-11-08).

The owner's spec:
- Pairs whose foothold k (the owner's surface rule: each wall / floor / ceiling face's new part <= k x its seen part,
  in the after image; objects 20% seen; foothold_seen_k.py) is <= K, with K chosen from the k example sheets.
- |turn| + |look| <= 90 deg. No rule 1, as in perfect 26 / 52.
- Every base image is the context of at least 2 pairs; the rest come from any context image, so neutral views that
  show a lot can serve as the context of more pairs. The set is 4 x 26,673 = 106,692 pairs, the "104k" size in the
  owner's naming (multi_52 holds 2 x 26,673 = 53,346).
- More balanced (not perfectly) across angles and distances. Most distances may stay small, but larger distances
  should appear when the angles and surfaces are simple. No over-representation of views of the floor or ceiling.

How that is implemented:
- Angle bins of |turn| + |look|: 0, 0-15, 15-30, 30-45, 45-60, 60-75, 75-90 deg. Distance bins: 0, 0-0.5, 0.5-1,
  1-2, 2-4, 4-8, over 8 m.
- "More balanced, not perfectly": each bin's target share is proportional to the square root of its share of the
  eligible pairs (halfway, on a log scale, between the natural spread and a flat one).
- Larger distances only when simple: pairs over 2 m need |turn| + |look| <= 30 deg and k <= 2 (each face at least a
  third seen).
- Floor / ceiling: the after image's own pitch is put in five classes (steep down < -45, down -45 to -25, level -25 to
  +10, up +10 to +35, steep up > +35 deg). Their target shares are their shares among all base images, so floor and
  ceiling views appear as often as they exist in the data, not more.
- Selection: pair weights are fitted (iterative proportional fitting) so the weighted pool matches the three sets of
  target shares. Each base image then gets 2 partners drawn by weight; the remaining pairs are drawn by weight from
  the whole pool, with at most --cap pairs per context image. The weights are refitted against the shares actually
  reached, a few rounds, so the 2-per-image part does not skew the result.
- A base image with fewer than 2 eligible partners gets its lowest-k partners within the 90 deg cap (ties: smaller
  rotation, then shorter distance), like perfect 26 / 52; their count is reported.

Outputs, in runs/pairs/ (training loader format, like make_perfect_sets.py):
- balanced104_seenk<K>.npz: the 106,692 pairs, no same-image examples.
- base_balanced104_seenk<K>.npz: the base image set (every training image once alone, motion 0) plus the pairs.
- balanced104_seenk<K>.json: the report (shares by angle, distance, turn, look and view pitch; pairs per context).
Usage: python make_balanced_set.py --k 3 [--seed 0] [--cap 12] [--measurements foothold_seenk --k_column needed_k_seen]
"""
import argparse
import json
import os

import numpy as np

import make_run_pairs as mrp
from make_perfect_sets import CELLS, cell_of

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.join(HERE, 'runs', 'pairs')
A_EDGES, A_NAMES = [0, 15, 30, 45, 60, 75, 90], ['0', '0-15', '15-30', '30-45', '45-60', '60-75', '75-90']
D_EDGES, D_NAMES = [0.015, 0.5, 1, 2, 4, 8], ['0', '0-0.5', '0.5-1', '1-2', '2-4', '4-8', 'over 8']
P_EDGES, P_NAMES = [-45, -25, 10, 35], ['steep down', 'down', 'level', 'up', 'steep up']
T_EDGES, T_NAMES = [0, 30, 60, 90, 120, 180], ['0', 'up to 30', '30-60', '60-90', '90-120', '120-180']


def abin(rot):
    return np.where(rot <= 0, 0, np.minimum(np.ceil(rot / 15).astype(np.int64), 6))


def dbin(dist):
    return np.searchsorted(np.array(D_EDGES), dist, side='left')  # 0 for <= 1.5 cm, ..., 6 for > 8 m


def pbin(pitch):
    return np.searchsorted(np.array(P_EDGES), pitch, side='left')  # (-inf,-45], (-45,-25], (-25,10], (10,35], >35


def tbin(x):
    return np.where(x <= 0, 0, np.searchsorted(np.array(T_EDGES), x, side='left'))


TL_EDGES, TL_NAMES = [0, 5, 15, 30, 45, 60, 75, 90], ['0', '1-5', '5-15', '15-30', '30-45', '45-60', '60-75', '75-90']
D8_EDGES, D8_NAMES = [0.015, 0.5, 1, 2, 4, 8, 16], ['0', '0-0.5', '0.5-1', '1-2', '2-4', '4-8', '8-16', 'over 16']
# --balance owner: the owner's targets after reviewing the first balanced104 (2026-11-08), as % of all examples (the
# self pairs, ~8.2%, are the rest). Turns and looks spread more (looks 30-45 and 45-60 about double the first build's
# 3.6% / 1.7%); distances 0 to 2 m evened out, 2-4 m below them, then about halving per bin (4-8 and 8-16 m were
# right). A bin asking for more pairs than the pool has gets all of them; the rest goes to the other bins.
OWNER = {'turn': [24.2, 9.0, 17.0, 21.5, 12.0, 5.0, 2.3, 0.8],
         'look': [26.3, 21.0, 20.0, 13.0, 7.2, 3.3, 1.0, 0.0],
         'distance': [7.5, 20.0, 20.0, 20.0, 13.5, 7.0, 3.0, 0.8]}


def tlbin(x):
    return np.where(x <= 0, 0, np.searchsorted(np.array(TL_EDGES), x, side='left'))  # 0, (0,5], (5,15], ... (75,90]


def d8bin(dist):
    return np.searchsorted(np.array(D8_EDGES), dist, side='left')  # 0 for <= 1.5 cm, ..., 7 for > 16 m


def clip_targets(t, avail):
    """target shares t (sum 1) limited to avail (the share each bin's whole pool would be); the excess goes to the
    other bins in proportion"""
    t = t / t.sum()
    fixed = np.zeros(len(t), bool)
    for _ in range(len(t)):
        over = ~fixed & (t > avail)
        if not over.any():
            break
        fixed |= over
        t = np.where(fixed, np.minimum(t, avail), t)
        free = ~fixed
        t[free] *= (1 - t[fixed].sum()) / t[free].sum()
    return t


def shares(b, n):
    return np.bincount(b, minlength=n) / max(1, len(b))


def ipf(groups, targets, w, iters=50):
    """scale w so the weighted share of each group matches its target, for every grouping"""
    for _ in range(iters):
        for g, t in zip(groups, targets):
            cur = np.bincount(g, weights=w, minlength=len(t)) / w.sum()
            f = np.where(cur > 0, t / np.maximum(cur, 1e-12), 0)
            w = w * f[g]
    return w


def topk_per_group(group, score, k):
    """indices of the k highest scores in each group"""
    o = np.lexsort((-score, group))
    g = group[o]
    first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    rank = np.arange(len(g)) - np.repeat(first, np.diff(np.r_[first, len(g)]))
    return o[rank < k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=float, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cap', type=int, default=None,
                    help='most pairs with the same context image, and the same after image (default: 3 x the average '
                         'per image, 12 at the 104k size)')
    ap.add_argument('--size', type=int, default=None, help='examples in the set (default 4 x 26,673 = 106,692)')
    ap.add_argument('--no_far_rule', action='store_true',
                    help='drop the rule that pairs over 2 m need |turn| + |look| <= 30 and k <= 2 (owner, 2026-11-08)')
    ap.add_argument('--axis_cap', action='store_true',
                    help='rotation cap |turn| <= 90 and |look| <= 90 (up to 180 in total; owner, 2026-11-08) instead '
                         'of |turn| + |look| <= 90')
    ap.add_argument('--a_power', type=float, default=0.5, help='angle target share ~ pool share ** a_power')
    ap.add_argument('--d_power', type=float, default=0.5, help='distance target share ~ pool share ** d_power')
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--balance', choices=('sqrt', 'owner'), default='sqrt',
                    help="sqrt: |turn| + |look| and distance bins ~ sqrt(pool share), view pitch held; owner: the "
                         "owner's turn, look and distance targets (OWNER), view pitch free")
    ap.add_argument('--measurements', default='foothold_seenk')
    ap.add_argument('--k_column', default='needed_k_seen')
    ap.add_argument('--tag', default='')
    ap.add_argument('--name', default=None, help='output name (overrides the default name and --tag)')
    ap.add_argument('--strict', action='store_true', help='fallback pairs only with k <= K (left out by the far rule)')
    ap.add_argument('--self_fill', action='store_true',
                    help='as --strict, then each missing slot of an image short of 2 is the image paired with itself, '
                         'no motion (owner, 2026-11-08); writes balanced104.npz')
    a = ap.parse_args()
    a.strict = a.strict or a.self_fill
    z = np.load(os.path.join(PAIRS, a.measurements + '_measurements.npz'))
    settings = json.loads(str(z['settings']))
    images = z['images']
    N = len(images)
    paths, pose, room_of = mrp.load_images(settings['dataset'], set(json.load(open(settings['exclude_rooms']))))
    assert [str(p) for p in paths] == [str(p) for p in images]
    B, A, M, K_all = z['before'], z['after'], z['action'], z[a.k_column]
    rot_all = np.abs(M[:, 0]) + np.abs(M[:, 1])
    dist_all = np.sqrt((M[:, 2:].astype(np.float64) ** 2).sum(1))
    in_cap = ((np.abs(M[:, 0]) <= 90) & (np.abs(M[:, 1]) <= 90)) if a.axis_cap else (rot_all <= 90)
    simple_far = (dist_all <= 2.0) | ((rot_all <= 30) & (K_all <= 2)) | a.no_far_rule
    pool = np.flatnonzero(in_cap & (K_all <= a.k) & simple_far)
    b, af, k = B[pool], A[pool], K_all[pool]
    rot, dist = rot_all[pool], dist_all[pool]
    ga, gd, gp = abin(rot), dbin(dist), pbin(pose[af, 4])
    n_total, n_req = (a.size or 4 * N), 2
    a.cap = a.cap or int(round(3 * n_total / N))
    print(f'{len(pool):,} eligible pairs (k <= {a.k:g}, ' + ('|turn| <= 90 and |look| <= 90' if a.axis_cap else
          '|turn| + |look| <= 90') + ('' if a.no_far_rule else ', over 2 m only if <= 30 deg and k <= 2') + ')')

    # -- base images with fewer than 2 eligible partners: their lowest-k partners within the cap (k, then the target
    #    area of objects / outside without a foothold, rotation, distance; the perfect 26 / 52 ranking), or at any
    #    angle for an image with fewer than 2 partners within the cap at all. --strict: only fallback pairs with k <= K
    #    (pairs left out by the far rule alone), within the cap.
    cnt = np.bincount(b, minlength=N)
    short = np.flatnonzero(cnt < n_req)
    zo = np.load(os.path.join(PAIRS, 'foothold_all_measurements.npz'))
    assert np.array_equal(zo['before'], B) and np.array_equal(zo['after'], A)
    obj_area = zo['no_foothold_object'] + zo['no_foothold_outside']
    in_pool = np.zeros(len(B), bool)
    in_pool[pool] = True
    fallback = np.zeros(0, np.int64)
    n_in_cap = np.bincount(B[in_cap], minlength=N)
    for allowed in ((in_cap & (K_all <= a.k),) if a.strict else (in_cap, ~in_cap & (n_in_cap[B] < n_req))):
        have = np.bincount(np.r_[b, B[fallback]], minlength=N)
        need_img = np.flatnonzero(have < n_req)
        fb = np.flatnonzero(allowed & np.isin(B, need_img) & ~in_pool)
        fb = fb[np.lexsort((dist_all[fb], rot_all[fb], obj_area[fb], K_all[fb], B[fb]))]
        first = np.r_[0, np.flatnonzero(np.diff(B[fb])) + 1]
        rank = np.arange(len(fb)) - np.repeat(first, np.diff(np.r_[first, len(fb)]))
        fallback = np.r_[fallback, fb[rank < (n_req - have[B[fb]])]]
    have = np.bincount(np.r_[b, B[fallback]], minlength=N)
    still = np.flatnonzero(have < n_req)
    self_img = np.repeat(np.arange(N), np.maximum(n_req - have, 0)) if a.self_fill else np.zeros(0, np.int64)
    if a.self_fill:
        print(f'{len(self_img):,} self pairs (image with itself, no motion) for the {len(still):,} images still short')
    print(f'{len(short):,} base images have < {n_req} eligible partners; {len(fallback):,} fallback pairs '
          f'({int((K_all[fallback] <= a.k).sum()):,} of them k <= {a.k:g} but over 2 m, '
          f'{int(np.isinf(K_all[fallback]).sum()):,} with objects failing, {int((rot_all[fallback] > 90).sum()):,} over 90 deg); '
          f'{len(still):,} images still short')

    # -- target shares
    n_real = n_total - len(self_img)
    if a.balance == 'sqrt':
        flat = lambda s, p: s ** p / (s ** p).sum()
        t_a, t_d = flat(shares(ga, 7), a.a_power), flat(shares(gd, 7), a.d_power)
        t_p = shares(gp, 5)  # after-image pitch classes at their share of the eligible pairs: floor / ceiling not boosted
        groups, targets, tnames = [ga, gd, gp], [t_a, t_d, t_p], ('angle', 'distance', 'pitch')
        fgroups = [abin(rot_all[fallback]), dbin(dist_all[fallback]), pbin(pose[A[fallback], 4])]
    else:
        tt, tlk = tlbin(np.abs(M[pool, 0])), tlbin(np.abs(M[pool, 1]))
        g8 = d8bin(dist)
        groups, tnames = [tt, tlk, g8], ('turn', 'look', 'distance')
        targets = [clip_targets(np.array(OWNER[n], float), np.bincount(g, minlength=8) / n_real)
                   for n, g in zip(('turn', 'look', 'distance'), groups)]
        fgroups = [tlbin(np.abs(M[fallback, 0])), tlbin(np.abs(M[fallback, 1])), d8bin(dist_all[fallback])]
        print('targets after the pool limits (% of all examples):',
              {n: [round(100 * v * n_real / n_total, 1) for v in t] for n, t in zip(('turn', 'look', 'distance'), targets)})
    rng = np.random.default_rng(a.seed)
    w = ipf(groups, targets, np.ones(len(pool)))
    gumbel = rng.gumbel(size=len(pool))
    fb_ctx = np.bincount(B[fallback], minlength=N)
    for r in range(a.rounds):
        score = np.log(np.maximum(w, 1e-300)) + gumbel
        req = topk_per_group(b, score, n_req)  # 2 per context (fewer where the pool has fewer)
        taken = np.zeros(len(pool), bool)
        taken[req] = True
        used = (np.bincount(b[req], minlength=N) + fb_ctx).tolist()
        used_t = (np.bincount(af[req], minlength=N) + np.bincount(A[fallback], minlength=N)).tolist()
        n_extra = n_total - len(req) - len(fallback) - len(self_img)
        rest = np.flatnonzero(~taken)
        o = rest[np.argsort(-score[rest], kind='stable')]
        extra = []
        for j, c, t in zip(o.tolist(), b[o].tolist(), af[o].tolist()):  # by score, under both caps
            if used[c] < a.cap and used_t[t] < a.cap:
                extra.append(j)
                used[c] += 1
                used_t[t] += 1
                if len(extra) == n_extra:
                    break
        extra = np.array(extra, np.int64)
        sel = np.r_[req, extra]
        gots = [shares(np.r_[g[sel], f], len(t)) for g, f, t in zip(groups, fgroups, targets)]
        err = max(np.abs(got - t).max() for got, t in zip(gots, targets))
        print(f'round {r + 1}: {len(sel) + len(fallback):,} pairs, largest share gap {err:.3f}')
        for g, t, got in zip(groups, targets, gots):
            w = w * np.where(got > 0, t / np.maximum(got, 1e-12), 1)[g]
    assert len(extra) == n_extra, f'only {len(extra):,} of {n_extra:,} extra pairs under the cap'

    # -- the set
    idx = np.r_[pool[sel], fallback]
    assert np.all(B[idx] != A[idx]) and len(set(zip(B[idx].tolist(), A[idx].tolist()))) == len(idx)
    bb, aa = np.r_[B[idx], self_img].astype(B.dtype), np.r_[A[idx], self_img].astype(A.dtype)
    mm = np.r_[M[idx], np.zeros((len(self_img), M.shape[1]), M.dtype)]
    kk = np.r_[K_all[idx], np.zeros(len(self_img))]
    assert len(bb) == n_total
    per_ctx = np.bincount(bb, minlength=N)
    assert (len(still) and not a.self_fill) or per_ctx.min() >= n_req
    cell = cell_of(mm)
    cell[len(idx):] = CELLS.index('same image')
    r_, d_ = np.abs(mm[:, 0]) + np.abs(mm[:, 1]), np.sqrt((mm[:, 2:].astype(np.float64) ** 2).sum(1))
    name = a.name or (('balanced104' if a.self_fill else f'balanced104_seenk{a.k:g}' + ('_strict' if a.strict else ''))
                      + a.tag)
    set_settings = {'pairing': name, 'source': f'runs/pairs/{a.measurements}_measurements.npz ({a.k_column})',
                    'k': a.k, 'caps': {'rotation_deg': 90, 'distance_m': None},
                    'rotation_cap': '|turn| <= 90 and |look| <= 90' if a.axis_cap else '|turn| + |look| <= 90',
                    'far_rule': 'none' if a.no_far_rule else 'over 2 m only if |turn| + |look| <= 30 and k <= 2',
                    'per_context': (f'>= {n_req}: pairs with k <= {a.k:g} where possible (fallback only k <= {a.k:g}), '
                                    'each missing slot the image with itself, no motion' if a.self_fill else
                                    f'>= {n_req} where possible at k <= {a.k:g} (strict: fallback only k <= {a.k:g})'
                                    if a.strict else
                                    f'>= {n_req} (fallback: lowest k, then unmatched object area, within 90 deg where '
                                    'possible)') + f', at most {a.cap}; at most {a.cap} per after image (extra pairs)',
                    'balance': (f'target shares ~ pool share ** {a.a_power:g} (angle bins), ** {a.d_power:g} (distance '
                                'bins); after-image pitch classes at their pool share' if a.balance == 'sqrt' else
                                f"owner's targets (% of all examples) {OWNER}, limited by the pool; view pitch free"),
                    'seed': a.seed,
                    'dataset': settings['dataset'], 'exclude_rooms': settings['exclude_rooms'],
                    'action_scale': [60, 60, 1.0, 1.0, 0.4]}
    write = lambda nm, b_, a_, m_, k_, c_, st: np.savez(
        os.path.join(PAIRS, nm + '.npz'), images=images, before=b_, after=a_, action=m_, cell=c_,
        cell_names=np.array(CELLS), needed_k=k_, action_keys=np.array(mrp.ACTION_KEYS), settings=json.dumps(st))
    write(name, bb, aa, mm, kk, cell, set_settings)
    i = np.arange(N, dtype=bb.dtype)
    write('base_' + name, np.r_[i, bb], np.r_[i, aa], np.r_[np.zeros((N, mm.shape[1]), mm.dtype), mm],
          np.r_[np.zeros(N), kk], np.r_[np.full(N, CELLS.index('same image'), cell.dtype), cell],
          dict(set_settings, pairing='base_' + name, same_image='all'))
    pct = lambda x: [round(100 * float(v), 1) for v in x]
    turn, look = np.abs(mm[:, 0]), np.abs(mm[:, 1])
    tl = np.zeros((6, 6))
    np.add.at(tl, (tbin(turn), tbin(look)), 1)
    report = {'settings': set_settings, 'pairs': int(n_total), 'eligible_pool': int(len(pool)),
              'fallback_pairs': int(len(fallback)), 'images_short_of_2': int(len(still)),
              'self_pairs': int(len(self_img)),
              'pairs_per_context': {'min': int(per_ctx.min()), 'median': float(np.median(per_ctx)),
                                    'max': int(per_ctx.max()),
                                    'histogram': {str(c): int((per_ctx == c).sum()) for c in range(a.cap + 1)}},
              'max_times_as_after_image': int(np.bincount(aa, minlength=N).max()),
              'balance_targets_pct_of_real_pairs': {n: pct(t) for n, t in zip(tnames, targets)},
              'angle_bins': A_NAMES, 'angle_pool_pct': pct(shares(ga, 7)),
              'angle_set_pct': pct(shares(abin(r_), 7)),
              'distance_bins': D_NAMES, 'distance_pool_pct': pct(shares(gd, 7)),
              'distance_set_pct': pct(shares(dbin(d_), 7)),
              'pitch_classes': P_NAMES, 'pitch_pool_pct': pct(shares(gp, 5)),
              'pitch_set_pct': pct(shares(pbin(pose[aa, 4]), 5)),
              'turn_look_bins': T_NAMES, 'turn_pct': pct(shares(tbin(turn), 6)), 'look_pct': pct(shares(tbin(look), 6)),
              'turn_by_look_pct': (100 * tl / n_total).round(1).tolist(),
              'cells': {c: int((cell == j).sum()) for j, c in enumerate(CELLS)},
              'k_quantiles_10_50_90': np.quantile(kk, [.1, .5, .9]).round(2).tolist(),
              'rotation_quantiles_10_50_90': np.quantile(r_, [.1, .5, .9]).round(1).tolist(),
              'distance_quantiles_10_50_90': np.quantile(d_, [.1, .5, .9]).round(2).tolist()}
    with open(os.path.join(PAIRS, name + '.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({x: y for x, y in report.items() if x != 'settings'}, indent=1))
    print(f'wrote runs/pairs/{name}.npz, base_{name}.npz, {name}.json')


if __name__ == '__main__':
    main()
