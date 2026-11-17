"""Test-room chains for evaluating world-model predictors (owner's request, 2026-11-10).

The 16 rooms of probes/test_rooms.json, with the same rules that made balanced267 and the world-model training chains:
1. every ordered same-room pair with |turn| <= 90 and |look| <= 90 (balanced267's --axis_cap, no distance cap);
2. foothold k measured exactly as foothold_seen_k.py does (its own job function): each wall / floor / ceiling face's new
   part <= k x its seen part in the after image, objects / outside 20% seen, 5% allowance; pool = needed_k_seen <= 3;
3. make_balanced_set.py's selection with the owner's turn / look / distance targets (same helper functions): 10 pairs
   per image on average (balanced267's 266,730 / 26,673), at least 2 per context image where the pool allows, at most
   30 per context and per after image, 4 refitting rounds. No same-image fillers: an image short of partners just has
   fewer (the fillers would be dropped below anyway);
4. chains: pairs A -> B of that set whose B has a pair B -> C in the set with C != A (the "pairs with a child" rule
   used for the world-model training chains).

Output: runs/pairs/wm_eval_test_rooms.npz (training loader format plus pose and the needed k) and .json (report).
CPU only (the measurement uses foothold_seen_k.job in a process pool).
Usage: python wm_eval_set.py [--workers 12]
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
K_MAX, PER_IMAGE, N_REQ, ROUNDS, SEED = 3.0, 10, 2, 4, 0


def children_count(b, a, n):
    """for each pair A -> B: the number of pairs B -> C in the same set with C != A"""
    order = np.argsort(b, kind='stable')
    cuts = np.searchsorted(b[order], np.arange(n + 1))
    out = np.zeros(len(b), np.int64)
    for i in range(len(b)):
        kids = a[order[cuts[a[i]]:cuts[a[i] + 1]]]
        out[i] = int((kids != b[i]).sum())
    return out


def select_balanced(B, A, M, n_img, n_total, rng):
    """make_balanced_set.py's owner-balance selection (2 per context, rest by score under caps, refit rounds)"""
    dist = np.sqrt((M[:, 2:].astype(np.float64) ** 2).sum(1))
    groups = [mbs.tlbin(np.abs(M[:, 0])), mbs.tlbin(np.abs(M[:, 1])), mbs.d8bin(dist)]
    targets = [mbs.clip_targets(np.array(mbs.OWNER[n], float), np.bincount(g, minlength=8) / n_total)
               for n, g in zip(('turn', 'look', 'distance'), groups)]
    cap = int(round(3 * n_total / n_img))
    n_total = min(n_total, len(B))
    w = mbs.ipf(groups, targets, np.ones(len(B)))
    gumbel = rng.gumbel(size=len(B))
    for r in range(ROUNDS):
        score = np.log(np.maximum(w, 1e-300)) + gumbel
        req = mbs.topk_per_group(B, score, N_REQ)
        taken = np.zeros(len(B), bool)
        taken[req] = True
        used, used_t = np.bincount(B[req], minlength=n_img).tolist(), np.bincount(A[req], minlength=n_img).tolist()
        rest = np.flatnonzero(~taken)
        extra = []
        for j in rest[np.argsort(-score[rest], kind='stable')].tolist():
            c, t = int(B[j]), int(A[j])
            if used[c] < cap and used_t[t] < cap:
                extra.append(j)
                used[c] += 1
                used_t[t] += 1
                if len(req) + len(extra) == n_total:
                    break
        sel = np.r_[req, np.array(extra, np.int64)]
        gots = [mbs.shares(g[sel], len(t)) for g, t in zip(groups, targets)]
        print(f'  round {r + 1}: {len(sel):,} pairs, largest share gap '
              f'{max(np.abs(got - t).max() for got, t in zip(gots, targets)):.3f}', flush=True)
        for g, t, got in zip(groups, targets, gots):
            w = w * np.where(got > 0, t / np.maximum(got, 1e-12), 1)[g]
    return np.sort(sel), targets


def spread(M):
    dist = np.sqrt((M[:, 2:].astype(np.float64) ** 2).sum(1))
    g = {'turn': mbs.tlbin(np.abs(M[:, 0])), 'look': mbs.tlbin(np.abs(M[:, 1])), 'distance': mbs.d8bin(dist)}
    return {k: [round(100 * x, 1) for x in mbs.shares(v, 8)] for k, v in g.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--dataset', default=os.path.join(ROOT, 'dataset'))
    ap.add_argument('--test_rooms', default=os.path.join(ROOT, 'probes', 'test_rooms.json'))
    a = ap.parse_args()
    t0 = time.time()
    test_rooms = set(json.load(open(a.test_rooms)))
    paths_all, pose_all, _ = mrp.load_images(a.dataset, set())
    keep = np.flatnonzero([p.rsplit('/', 1)[0] in test_rooms for p in paths_all])
    paths, pose = [paths_all[i] for i in keep], pose_all[keep]
    rooms = np.array([p.rsplit('/', 1)[0] for p in paths])
    assert set(rooms) == test_rooms, sorted(test_rooms - set(rooms))
    room_id = np.unique(rooms, return_inverse=True)[1]
    n_img = len(paths)

    # 1. candidates: all ordered same-room pairs within the axis cap
    bs, as_ = [], []
    for r in range(room_id.max() + 1):
        idx = np.flatnonzero(room_id == r)
        b, af = np.meshgrid(idx, idx, indexing='ij')
        b, af = b[b != af], af[b != af]
        m = mrp.motion(pose, b, af)
        ok = (np.abs(m[:, 0]) <= 90) & (np.abs(m[:, 1]) <= 90)
        bs.append(b[ok])
        as_.append(af[ok])
    B, A = np.concatenate(bs), np.concatenate(as_)
    M = mrp.motion(pose, B, A)
    print(f'{n_img:,} test-room images in {len(test_rooms)} rooms; {len(B):,} ordered pairs within |turn|, |look| <= 90',
          flush=True)

    # 2. the foothold measurement (foothold_seen_k.job), one job per room
    cfg = dict(fp.DEFAULTS)
    cuts = np.r_[np.flatnonzero(np.r_[True, np.diff(room_id[B]) != 0]), len(B)]
    jobs = [(a.dataset, paths, list(zip(B[lo:hi].tolist(), A[lo:hi].tolist())), cfg) for lo, hi in zip(cuts[:-1], cuts[1:])]
    rows = np.zeros((len(B), 5))
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(fsk.job, jobs)):
            rows[cuts[k]:cuts[k + 1]] = r[0]
            print(f'  room {k + 1} / {len(jobs)}: {cuts[k + 1]:,} / {len(B):,} pairs, {time.time() - t0:.0f} s', flush=True)
    K, seen = rows[:, 2], rows[:, 0]
    pool_idx = np.flatnonzero(K <= K_MAX)
    print(f'pool: {len(pool_idx):,} pairs with k <= {K_MAX:g}', flush=True)

    # 3. the balanced selection
    rng = np.random.default_rng(SEED)
    sel, targets = select_balanced(B[pool_idx], A[pool_idx], M[pool_idx], n_img, PER_IMAGE * n_img, rng)
    idx = pool_idx[sel]
    b, af, m, k = B[idx], A[idx], M[idx], K[idx]

    # 4. chains: pairs with a child in the set
    nchild = children_count(b, af, n_img)
    has_child = nchild > 0
    print(f'set: {len(idx):,} pairs; {int(has_child.sum()):,} with a child; {int(nchild.sum()):,} two-step chains',
          flush=True)
    out = os.path.join(PAIRS, 'wm_eval_test_rooms')
    settings = {'pairing': 'wm_eval_test_rooms', 'rooms': sorted(test_rooms), 'k': K_MAX,
                'k_column': 'needed_k_seen (foothold_seen_k.job)', 'rotation_cap': '|turn| <= 90 and |look| <= 90',
                'per_image': PER_IMAGE, 'per_context_min': N_REQ, 'cap': int(round(3 * PER_IMAGE)),
                'balance': "make_balanced_set.py owner targets (OWNER), limited by the pool", 'seed': SEED,
                'dataset': a.dataset, 'caps': {'rotation_deg': 90, 'distance_m': None},
                'action_scale': [60, 60, 1.0, 1.0, 0.4], 'same_image_pairs': 0}
    np.savez(out + '.npz', images=np.array(paths), pose=pose, before=b.astype(np.int32), after=af.astype(np.int32),
             action=m, needed_k=k, seen=seen[idx].astype(np.float32), has_child=has_child, n_children=nchild,
             action_keys=np.array(mrp.ACTION_KEYS), settings=json.dumps(settings))
    report = {'settings': settings, 'images': n_img, 'candidates': int(len(B)), 'pool_k_le_3': int(len(pool_idx)),
              'pairs': int(len(idx)), 'pairs_with_child': int(has_child.sum()), 'two_step_chains': int(nchild.sum()),
              'contexts_used': int(len(np.unique(b))),
              'targets_pct': {n: [round(100 * v, 1) for v in t] for n, t in zip(('turn', 'look', 'distance'), targets)},
              'spread_pct_pairs_with_child': spread(m[has_child]),
              'bins': {'turn_look': mbs.TL_NAMES, 'distance': mbs.D8_NAMES},
              'seconds': round(time.time() - t0, 1)}
    with open(out + '.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({x: y for x, y in report.items() if x != 'settings'}, indent=1))
    print(f'wrote {out}.npz and .json')


if __name__ == '__main__':
    main()
