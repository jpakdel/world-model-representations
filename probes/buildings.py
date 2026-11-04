"""Which scenes of the BEHAVIOR-1K view dataset are parts of one building -> probes/buildings.json.

Several scenes are cut from one building: each *_int house has a *_garden twin (the same house turned by a multiple of
90 deg and shifted), the five school scenes are one school, and most commercial scenes share restroom blocks or
kitchens. linear_probe.py picks its test rooms per building, so that one physical room never sits on both sides of
the split.

Rule: two scenes are one building if at least MIN_MATCH object models line up between them, i.e. after the best
z-rotation (0/90/180/270 deg) and shift, an object of that model in one scene lies within 10 cm of one in the other.
Only models used at most 3 times in a scene count, so a regular grid of one light or shelf model cannot line up by
chance. Pairs either reach 11+ (11 to 50) or stay at 2 or fewer, so the rule does not depend on the exact threshold;
the script prints both. Buildings are joined transitively. Input: dataset/<scene>/objects.json. CPU only, ~1 min.
Usage: python buildings.py"""
import collections
import itertools
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(os.path.dirname(HERE), "dataset")
MIN_MATCH, NEAR_M, MAX_COPIES = 10, 0.1, 3


def rare_models(scene):
    """model name -> positions of its objects, for models used at most MAX_COPIES times in the scene"""
    g = collections.defaultdict(list)
    for o in json.load(open(os.path.join(DS, scene, "objects.json")))["objects"]:
        g[o["name"].rsplit("_", 1)[0]].append(o["position"])
    return {k: np.array(v, float) for k, v in g.items() if len(v) <= MAX_COPIES}


def matched(ga, gb):
    """number of shared models that line up under the best rotation + shift (the shift most object pairs agree on)"""
    common = sorted(set(ga) & set(gb))
    best = 0
    for k in range(4):
        th = k * np.pi / 2
        R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        shifts = np.concatenate([(gb[m][None] - (ga[m] @ R.T)[:, None]).reshape(-1, 3) for m in common])
        t = np.array(collections.Counter(map(tuple, np.round(shifts, 1))).most_common(1)[0][0])
        best = max(best, sum((np.linalg.norm((ga[m] @ R.T + t)[:, None] - gb[m][None], axis=2) < NEAR_M).any()
                             for m in common))
    return best


scenes = sorted(s for s in os.listdir(DS) if os.path.isfile(os.path.join(DS, s, "objects.json")))
models = {s: rare_models(s) for s in scenes}
parent = {s: s for s in scenes}


def root(s):
    while parent[s] != s:
        s = parent[s]
    return s


low, high = 0, None
for a, b in itertools.combinations(scenes, 2):
    n = matched(models[a], models[b]) if set(models[a]) & set(models[b]) else 0
    if n >= MIN_MATCH:
        parent[root(a)] = root(b)
        high = n if high is None else min(high, n)
    else:
        low = max(low, n)
groups = collections.defaultdict(list)
for s in scenes:
    groups[root(s)].append(s)
out = {g[0]: g for g in sorted(groups.values())}  # building name = its first scene
json.dump(out, open(os.path.join(HERE, "buildings.json"), "w"), indent=1)
print(f"{len(scenes)} scenes -> {len(out)} buildings; joined pairs line up >= {high} models, the rest <= {low}")
for name, g in out.items():
    if len(g) > 1:
        print(f"  {name}: {', '.join(g)}")
