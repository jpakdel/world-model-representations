"""The perfect 26 and perfect 52 pair sets (owner, 2026-11-05): every base image as the context once (26) or twice (52),
with the target its lowest-k partner(s). No caps, no rule 1. k is the foothold needed k with objects at 20% seen.
Ties are broken by fewer unmatched objects, then the smaller rotation, then the shorter distance.

Read from runs/pairs/foothold_top5_by_k.npz (foothold_conditions.py): rank 1 -> perfect 26, ranks 1 and 2 -> perfect 52.
Written in the training loader's format (src/datasets/behavior_pairs.py): runs/pairs/perfect26.npz, perfect52.npz,
each with a .json report. These are pairs only, with no same-image examples. The motion is divided by the current
recipe's action_scale (60 deg, 60 deg, 1 m, 1 m, 0.4 m).
base_perfect26 (owner, 2026-11-06): the base image set (every training image once alone, motion 0) plus perfect 26,
53,346 examples, written to runs/pairs/base_perfect26.npz (owner's notation: same_26 + multi_26).
base_perfect52 (owner, 2026-11-06): the base image set plus perfect 52 (same_26 + multi_52), 80,019 examples.
Usage: python make_perfect_sets.py [name ...]   (default: perfect26 perfect52; also base_perfect26, base_perfect52)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = ('single: step', 'single: turn', 'single: look', 'combined: turn + look', 'combined: step + turn/look',
         'same image')
SETS = {'perfect26': ((1,), False), 'perfect52': ((1, 2), False), 'base_perfect26': ((1,), True),
        'base_perfect52': ((1, 2), True)}  # ranks, same image


def cell_of(m):
    turn, look = m[:, 0] != 0, m[:, 1] != 0
    step = np.sqrt((m[:, 2:].astype(np.float64) ** 2).sum(1)) > 0.015
    return np.where(step & ~turn & ~look, 0, np.where(~step & turn & ~look, 1, np.where(~step & ~turn & look, 2,
                    np.where(~step, 3, 4)))).astype(np.uint16)


def main():
    z = np.load(os.path.join(HERE, 'runs', 'pairs', 'foothold_top5_by_k.npz'))
    src = json.loads(str(z['settings']))
    images, rank = z['images'], z['rank']
    for name in (sys.argv[1:] or ('perfect26', 'perfect52')):
        ranks, same_image = SETS[name]
        sel = np.isin(rank, ranks)
        b, a, m, k = z['before'][sel], z['after'][sel], z['action'][sel], z['needed_k'][sel]
        assert np.all(np.bincount(b, minlength=len(images)) == len(ranks)), 'every base image as context exactly once/twice'
        assert np.all(b != a) and len(set(zip(b.tolist(), a.tolist()))) == len(b), 'no same-image or repeated pairs'
        cell = cell_of(m)
        if same_image:  # every base image once alone: before = after, motion 0
            i = np.arange(len(images), dtype=b.dtype)
            b, a = np.concatenate([i, b]), np.concatenate([i, a])
            m = np.concatenate([np.zeros((len(i), m.shape[1]), m.dtype), m])
            k = np.concatenate([np.zeros(len(i), k.dtype), k])
            cell = np.concatenate([np.full(len(i), CELLS.index('same image'), np.uint16), cell])
        settings = {'pairing': name, 'source': 'runs/pairs/foothold_top5_by_k.npz', 'ranks': list(ranks),
                    'same_image': 'all' if same_image else 'none',
                    'ranking': src['ranking'], 'face_k_rule': 'needed k (objects 20% seen); no caps, no rule 1',
                    'dataset': src['dataset'], 'exclude_rooms': src['exclude_rooms'],
                    'caps': {'rotation_deg': src['rotation_deg'], 'distance_m': src['distance_m']},
                    'action_scale': [60, 60, 1.0, 1.0, 0.4]}
        out = os.path.join(HERE, 'runs', 'pairs', name)
        np.savez(out + '.npz', images=images, before=b, after=a, action=m, cell=cell, cell_names=np.array(CELLS),
                 needed_k=k, action_keys=z['action_keys'], settings=json.dumps(settings))
        rot = np.abs(m[:, 0]) + np.abs(m[:, 1])
        dist = np.sqrt((m[:, 2:].astype(np.float64) ** 2).sum(1))
        report = {'settings': settings, 'pairs': int(len(b)), 'context_images': int(len(np.unique(b))),
                  'cells': {c: int((cell == i).sum()) for i, c in enumerate(CELLS)},
                  'needed_k': {'0': int((k == 0).sum()), '(0,1]': int(((k > 0) & (k <= 1)).sum()),
                               '(1,5]': int(((k > 1) & (k <= 5)).sum()), '(5,inf)': int(((k > 5) & np.isfinite(k)).sum()),
                               'inf': int(np.isinf(k).sum())},
                  'rotation_deg_quantiles_10_50_90': np.quantile(rot, [.1, .5, .9]).round(1).tolist(),
                  'distance_m_quantiles_10_50_90': np.quantile(dist, [.1, .5, .9]).round(2).tolist()}
        with open(out + '.json', 'w') as f:
            json.dump(report, f, indent=1)
        print(name, json.dumps({k_: v for k_, v in report.items() if k_ != 'settings'}))


if __name__ == '__main__':
    main()
