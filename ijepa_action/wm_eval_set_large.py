"""A larger world-model evaluation set on the same 16 test rooms (owner's request, 2026-12-08: "increase the size of
the test chains to 20k then increase the planning for both 1 step and 2 step to 20k").

Built on top of runs/pairs/wm_eval_test_rooms.npz (wm_eval_set.py), whose pairs and rules are kept unchanged:
1. test chains (latent and decoded scores): 20,000 distinct two-step chains A -> B -> C of that set (pairs with a child,
   C != A, as before). The old evaluation drew 4,096 first pairs uniformly, then one random child each. Here every one
   of the 19,278 first pairs is used once with a random child, and the remaining 722 chains go to first pairs drawn
   uniformly without replacement, each with a child it does not already have. So every start pair weighs the same,
   as before, and no chain repeats.
2. one-step planning goals: every small-step pair of the 16 rooms that passes the visibility rule. A small step is the
   planner's box (|turn| and |look| <= 45 deg, horizontal distance <= 1 m, |height| <= 0.4 m, the --plan_angle /
   --plan_dist defaults of wm_train_eval.py); the visibility rule is the eval set's own: foothold k <= 3 measured by
   foothold_seen_k.job. All 33,772 ordered small-step pairs are measured; 10,117 pass. That is every such goal the
   2,448 test images hold, so 20,000 distinct one-step goals do not exist (14,157 have any finite k at all).
3. two-step planning goals: 20,000 distinct chains A -> B -> C whose two pairs are both small-step pairs that pass the
   rule (C != A), out of the 52,287 such chains. Chosen round by round: each round gives every start pair A -> B that
   still has an unused child one more random child; the last, partial round picks its start pairs at random. So the
   start pairs weigh as equally as their child counts allow, not exactly the same (1, 2 or 3 goals each: 1,337 /
   4,797 / 3,023 start pairs; Opus review 2026-12-08, the do-not-move miss is 0.677 m as built vs 0.675 m exactly
   equal and 0.686 m uniform over chains).
Review notes (Opus, 2026-12-08: fair, with caveats): every encoder gets identical lists; no training-room leakage;
the do-not-move baseline matches the old goals (one step 0.501 vs 0.507 m, two steps 0.677 vs 0.676 m); but the
room mix differs from the old 4,096 chains / 1,028 goals, so new scores are not directly comparable with Table 4
(bridge: the 19,200-step predictors are also evaluated on the old set). chain_first and the goal lists are in room
order: never slice [:N]; evaluate() draws seeded random subsets.
All draws use one seeded generator (seed 0), so every encoder gets the same chains and goals.

The old evaluation took the first 1,028 small-step goals in the set's room order, so its one-step goals came from 10
of the 16 rooms; here every goal is used or the draw is random.

Output: runs/pairs/wm_eval_test_rooms_large.npz (the old set's arrays, plus chain_first / chain_second, goal1_*,
goal2_*) and .json (counts, per-room counts, motion spreads against the full pools).
CPU only. Usage: python wm_eval_set_large.py [--workers 3]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import foothold_pairs as fp
import foothold_seen_k as fsk
import make_balanced_set as mbs
import make_run_pairs as mrp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAIRS = os.path.join(HERE, 'runs', 'pairs')
K_MAX, SEED = 3.0, 0
N_CHAINS, N_GOAL2 = 20000, 20000
PLAN_ANGLE, PLAN_DIST, PLAN_HEIGHT = 45.0, 1.0, 0.4


def small_step(m):
    """the planner's box, computed exactly as wm_train_eval.py evaluate()'s local() does, in float32 (many moves are
    exactly 1.00 m, so float64 would put about 100 boundary pairs on the other side)"""
    m = np.asarray(m, np.float32)
    return ((np.abs(m[:, :2]) <= PLAN_ANGLE).all(1) & (np.sqrt((m[:, 2:4] ** 2).sum(1)) <= PLAN_DIST)
            & (np.abs(m[:, 4]) <= PLAN_HEIGHT))


def children(before, after):
    """for each pair A -> B: indices of the pairs B -> C with C != A (CSR: ptr, kid)"""
    n = int(max(before.max(), after.max())) + 1
    order = np.argsort(before, kind='stable')
    cuts = np.searchsorted(before[order], np.arange(n + 1))
    kids = [order[cuts[after[i]]:cuts[after[i] + 1]] for i in range(len(before))]
    kids = [k[after[k] != before[i]] for i, k in enumerate(kids)]
    ptr = np.r_[0, np.cumsum([len(k) for k in kids])].astype(np.int64)
    kid = np.concatenate(kids).astype(np.int64) if len(kids) else np.zeros(0, np.int64)
    return ptr, kid


def round_robin(ptr, kid, n_total, rng):
    """distinct (start pair, child) chains, every start pair weighted the same: round r gives each start pair with an
    unused child its r-th child of a random order; the last round picks start pairs at random"""
    n = len(ptr) - 1
    deg = np.diff(ptr)
    perm_kids = [kid[ptr[i]:ptr[i + 1]][rng.permutation(deg[i])] for i in range(n)]
    first, second = [], []
    r = 0
    while len(first) < n_total:
        live = np.flatnonzero(deg > r)
        if len(live) == 0:
            break
        need = n_total - len(first)
        if len(live) > need:
            live = np.sort(rng.choice(live, size=need, replace=False))
        first.extend(live.tolist())
        second.extend(perm_kids[i][r] for i in live)
        r += 1
    return np.array(first, np.int64), np.array(second, np.int64), r


def spread(M):
    """wm_eval_set.py's spread (3D distance)"""
    dist = np.sqrt((M[:, 2:].astype(np.float64) ** 2).sum(1))
    g = {'turn': mbs.tlbin(np.abs(M[:, 0])), 'look': mbs.tlbin(np.abs(M[:, 1])), 'distance': mbs.d8bin(dist)}
    return {k: [round(100 * x, 1) for x in mbs.shares(v, 8)] for k, v in g.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--dataset', default=os.path.join(ROOT, 'dataset'))
    ap.add_argument('--base', default=os.path.join(PAIRS, 'wm_eval_test_rooms.npz'))
    a = ap.parse_args()
    t0 = time.time()
    ev = dict(np.load(a.base))
    settings = json.loads(str(ev['settings']))
    test_rooms = set(settings['rooms'])
    paths_all, pose_all, _ = mrp.load_images(a.dataset, set())
    keep = np.flatnonzero([p.rsplit('/', 1)[0] in test_rooms for p in paths_all])
    paths, pose = [paths_all[i] for i in keep], pose_all[keep]
    assert list(map(str, ev['images'])) == list(paths), 'image list differs from the base eval set'
    assert np.allclose(ev['pose'], pose), 'poses differ from the base eval set'
    rooms = np.array([p.rsplit('/', 1)[0] for p in paths])
    room_names, room_id = np.unique(rooms, return_inverse=True)
    n_img = len(paths)
    rng = np.random.default_rng(SEED)

    # 1. 20,000 test chains from the base set
    b, af, m = ev['before'].astype(np.int64), ev['after'].astype(np.int64), ev['action']
    assert (b != af).all(), 'the base set has no same-image pairs'
    ptr, kid = children(b, af)
    deg = np.diff(ptr)
    starts = np.flatnonzero(deg > 0)
    assert len(starts) == int(ev['has_child'].sum())
    c_first, c_second, rounds_c = round_robin(ptr, kid, N_CHAINS, rng)
    assert len(c_first) == N_CHAINS and len(set(zip(c_first.tolist(), c_second.tolist()))) == N_CHAINS
    print(f'test chains: {N_CHAINS:,} from {len(starts):,} start pairs ({int(ptr[-1]):,} chains), {rounds_c} rounds',
          flush=True)

    # 2. every small-step pair of the 16 rooms, measured with the eval set's visibility rule
    bs, as_ = [], []
    for r in range(len(room_names)):
        idx = np.flatnonzero(room_id == r)
        bb, aa = np.meshgrid(idx, idx, indexing='ij')
        bb, aa = bb[bb != aa], aa[bb != aa]
        ok = small_step(mrp.motion(pose, bb, aa))
        bs.append(bb[ok])
        as_.append(aa[ok])
    B, A = np.concatenate(bs), np.concatenate(as_)
    cfg = dict(fp.DEFAULTS)
    cuts = np.r_[np.flatnonzero(np.r_[True, np.diff(room_id[B]) != 0]), len(B)]
    jobs = [(a.dataset, paths, list(zip(B[lo:hi].tolist(), A[lo:hi].tolist())), cfg) for lo, hi in zip(cuts[:-1], cuts[1:])]
    rows = np.zeros((len(B), 5))
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(fsk.job, jobs)):
            rows[cuts[k]:cuts[k + 1]] = r[0]
    K = rows[:, 2]
    ok = K <= K_MAX
    g1b, g1a = B[ok], A[ok]
    g1m = mrp.motion(pose, g1b, g1a)
    print(f'small-step pairs: {len(B):,}; with k <= {K_MAX:g}: {len(g1b):,} (one-step goals, all used); '
          f'finite k: {int(np.isfinite(K).sum()):,}', flush=True)
    # sanity: the base set's small-step pairs are all among them, with the same k
    base_small = small_step(m)
    code = lambda x, y: x * n_img + y
    pos = {c: i for i, c in enumerate(code(g1b, g1a).tolist())}
    hit = [pos.get(c, -1) for c in code(b[base_small], af[base_small]).tolist()]
    assert min(hit) >= 0, 'a small-step pair of the base set fails the rule here'
    assert np.allclose(K[ok][hit], ev['needed_k'][base_small]), 'k differs from the base set'

    # 3. 20,000 two-step goals from the chains of those pairs
    ptr2, kid2 = children(g1b, g1a)
    g2_first, g2_second, rounds_g = round_robin(ptr2, kid2, N_GOAL2, rng)
    assert len(g2_first) == N_GOAL2 and len(set(zip(g2_first.tolist(), g2_second.tolist()))) == N_GOAL2
    assert (g1a[g2_first] == g1b[g2_second]).all() and (g1a[g2_second] != g1b[g2_first]).all()
    print(f'two-step goals: {N_GOAL2:,} from {int((np.diff(ptr2) > 0).sum()):,} start pairs '
          f'({int(ptr2[-1]):,} chains), {rounds_g} rounds', flush=True)

    out = os.path.join(PAIRS, 'wm_eval_test_rooms_large')
    new_settings = {**settings, 'pairing': 'wm_eval_test_rooms_large', 'base': os.path.basename(a.base),
                    'test_chains': N_CHAINS, 'goal1': 'every small-step pair with k <= 3',
                    'goal2': N_GOAL2, 'small_step': {'turn_look_deg': PLAN_ANGLE, 'distance_m': PLAN_DIST,
                                                     'height_m': PLAN_HEIGHT}, 'seed_large': SEED}
    np.savez(out + '.npz', **{k: v for k, v in ev.items() if k != 'settings'}, settings=json.dumps(new_settings),
             chain_first=c_first, chain_second=c_second,
             goal1_before=g1b.astype(np.int32), goal1_after=g1a.astype(np.int32), goal1_action=g1m.astype(np.float32),
             goal1_k=K[ok].astype(np.float32),
             goal2_first=g2_first, goal2_second=g2_second)
    per_room = lambda idx: {str(room_names[r]): int(c) for r, c in enumerate(np.bincount(room_id[idx], minlength=len(room_names)))}
    report = {'settings': new_settings,
              'test_chains': {'n': N_CHAINS, 'start_pairs': int(len(starts)), 'chains_in_base_set': int(ptr[-1]),
                              'rounds': rounds_c, 'start_pairs_used': int(len(np.unique(c_first))),
                              'per_room_start_view': per_room(b[c_first]),
                              'spread_first_step': spread(m[c_first]), 'spread_second_step': spread(m[c_second]),
                              'spread_all_start_pairs': spread(m[starts])},
              'goal1': {'n': int(len(g1b)), 'small_step_pairs': int(len(B)), 'finite_k': int(np.isfinite(K).sum()),
                        'per_room': per_room(g1b), 'spread': spread(g1m),
                        'k_shares_le_1_2_3': [round(float((K[ok] <= t).mean()), 3) for t in (1, 2, 3)]},
              'goal2': {'n': N_GOAL2, 'chains_available': int(ptr2[-1]),
                        'start_pairs_with_child': int((np.diff(ptr2) > 0).sum()), 'rounds': rounds_g,
                        'start_pairs_used': int(len(np.unique(g2_first))), 'per_room': per_room(g1b[g2_first]),
                        'spread_first_step': spread(g1m[g2_first]), 'spread_second_step': spread(g1m[g2_second])},
              'bins': {'turn_look': mbs.TL_NAMES, 'distance': mbs.D8_NAMES}, 'seconds': round(time.time() - t0, 1)}
    with open(out + '.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ('settings', 'bins')}, indent=1))
    print(f'wrote {out}.npz and .json')


if __name__ == '__main__':
    main()
