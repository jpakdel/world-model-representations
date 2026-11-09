"""The 5 lowest-k partners of every base image as the context, and the conditions under which every base image gets
one (perfect 26) or two (perfect 52) partners.

Reads a wide measurement from foothold_pairs.py, by default runs/pairs/foothold_rot180_dist2_measurements.npz: every
ordered pair in a room within |turn| + |look| <= 180 deg and 2 m, at k = 5.

1. Top 5. For each context image, its partners are sorted by needed_k (objects at 20% seen), then by the target area
   of objects / outside without a foothold, then rotation, then distance. The first 5 are written to
   runs/pairs/foothold_top5_by_k.npz: 26,673 x 5 pairs, with rank, needed k (objects 20% / 10% / off), rule 1,
   rotation and distance. Caps and rule 1 are not applied to the ranking; they are reported.
2. Conditions. A pair is allowed under a scenario (rotation cap, distance cap, k, rule 1 on/off, object rule 20% /
   10% / off) if it is inside the caps, meets rule 1 when that is on, and its needed k for the object rule is <= k.
   For each scenario it prints how many base images have >= 1 and >= 2 allowed partners, and which views are left out.
Usage: python foothold_conditions.py [--name foothold_rot180_dist2]
"""
import argparse
import collections
import json
import os

import numpy as np

import make_run_pairs as mrp

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='foothold_rot180_dist2')
    a = ap.parse_args()
    z = np.load(os.path.join(HERE, 'runs', 'pairs', a.name + '_measurements.npz'))
    settings = json.loads(str(z['settings']))
    images = [str(p) for p in z['images']]
    N = len(images)
    b, af, m, rule1 = z['before'], z['after'], z['action'], z['rule1']
    k20, k10, k0 = z['needed_k'], z['needed_k_obj10'], z['needed_k_noobj']
    obj_area = z['no_foothold_object'] + z['no_foothold_outside']
    rot = np.abs(m[:, 0]) + np.abs(m[:, 1])
    dist = np.sqrt((m[:, 2:].astype(np.float64) ** 2).sum(1))
    paths, pose, room_of, anchor, move = mrp.load_images(settings['dataset'], set(json.load(open(settings['exclude_rooms']))),
                                                         details=True)
    assert [str(p) for p in paths] == images
    view = np.array(['start' if v == 'start' else ('look' if v.startswith('look') else v.split('_')[0])
                     for v in move.astype(str)])
    print(f'{len(b):,} measured ordered pairs (|turn| + |look| <= {settings["rotation_deg"]:g} deg, '
          f'<= {settings["distance_m"]:g} m), {N:,} base images')

    # -- 1. the 5 lowest-k partners of every context image
    order = np.lexsort((dist, rot, obj_area, k20, b))  # by context, then k, then object area, rotation, distance
    bo = b[order]
    first = np.r_[0, np.flatnonzero(np.diff(bo)) + 1]
    rank = np.arange(len(bo)) - np.repeat(first, np.diff(np.r_[first, len(bo)]))
    top = order[rank < 5]
    assert len(top) == 5 * N and np.all(np.bincount(b[top], minlength=N) == 5), 'every image needs 5 partners'
    top = top[np.lexsort((rank[rank < 5], b[top]))]
    out = os.path.join(HERE, 'runs', 'pairs', 'foothold_top5_by_k.npz')
    np.savez(out, images=np.array(images), before=b[top], after=af[top], action=m[top],
             rank=(np.tile(np.arange(1, 6), N)).astype(np.uint8), needed_k=k20[top], needed_k_obj10=k10[top],
             needed_k_noobj=k0[top], rule1=rule1[top], rotation_deg=rot[top].astype(np.float32),
             distance_m=dist[top].astype(np.float32), action_keys=np.array(mrp.ACTION_KEYS),
             settings=json.dumps(dict(settings, ranking='needed_k, then object area, rotation, distance; no caps')))
    print(f'wrote {out}: {len(top):,} pairs = {N:,} images x 5')
    t1 = top[0::5]
    ok_now = rule1 & (rot <= 60) & (dist <= 1.015) & (k20 <= 5)
    print('\nrank-1 partner of every image (the lowest needed k, no caps, rule 1 not applied):')
    print(f'  needed k: <= 1 {(k20[t1] <= 1).sum():,}; 1-5 {((k20[t1] > 1) & (k20[t1] <= 5)).sum():,}; 5-20 '
          f'{((k20[t1] > 5) & (k20[t1] <= 20)).sum():,}; > 20 {((k20[t1] > 20) & np.isfinite(k20[t1])).sum():,}; '
          f'inf: a surface the context never showed {(np.isinf(k20[t1]) & (obj_area[t1] <= settings["max_no_foothold"])).sum():,}, '
          f'objects fail it {(np.isinf(k20[t1]) & (obj_area[t1] > settings["max_no_foothold"])).sum():,}')
    print(f'  breaks rule 1 {(~rule1[t1]).sum():,}; over 60 deg {(rot[t1] > 60).sum():,}; over 1 m {(dist[t1] > 1.015).sum():,}; '
          f'meets all current rules {ok_now[t1].sum():,}')

    # -- 2. conditions for the perfect 26 / 52
    kcol = {'20%': k20, '10%': k10, 'off': k0}

    al = settings['max_no_foothold']

    def coverage(R, D, k, r1, obj):
        if np.isinf(k):
            # needed k is inf both when objects fail the pair and when a surface the context never showed appears; with
            # k unlimited every surface passes, so only the objects decide (their failing area is stored at 20%)
            assert obj in ('20%', 'off'), 'object failing area is stored at 20% only'
            things_ok = (obj_area <= al) if obj == '20%' else np.ones(len(b), bool)
        else:
            things_ok = kcol[obj] <= k
        allowed = (rot <= R) & (dist <= D + 0.015) & things_ok & (rule1 | (not r1))
        c = np.bincount(b[allowed], minlength=N)
        return c, allowed.sum()

    def line(label, R, D, k, r1, obj):
        c, n = coverage(R, D, k, r1, obj)
        left = c == 0
        types = ', '.join(f'{t} {v:,}' for t, v in collections.Counter(view[left]).most_common())
        print(f'  {label:44s} {n:9,d} {(c >= 1).sum():7,d} {(c < 1).sum():7,d} {(c >= 2).sum():7,d} {(c < 2).sum():7,d}   '
              f'{types}')

    head = f'  {"scenario":44s} {"pairs":>9s} {">=1":>7s} {"miss 26":>7s} {">=2":>7s} {"miss 52":>7s}   images with no partner'
    base = dict(R=60, D=1.0, k=5, r1=True, obj='20%')
    print('\none condition relaxed at a time (from 60 deg, 1 m, k 5, rule 1 on, objects 20%):')
    print(head)
    line('current rules', **base)
    for label, change in [('angle 90 deg', dict(R=90)), ('angle 120 deg', dict(R=120)), ('angle 180 deg', dict(R=180)),
                          ('distance 1.5 m', dict(D=1.5)), ('distance 2 m', dict(D=2.0)),
                          ('k 10', dict(k=10)), ('k 20', dict(k=20)), ('k unlimited', dict(k=np.inf)),
                          ('rule 1 off', dict(r1=False)), ('objects 10% seen', dict(obj='10%')),
                          ('object rule off', dict(obj='off'))]:
        line(label, **dict(base, **change))
    print('\nconditions relaxed together:')
    print(head)
    steps = [('90 deg, 1.5 m', dict(R=90, D=1.5)),
             ('+ rule 1 off', dict(R=90, D=1.5, r1=False)),
             ('+ objects 10% seen', dict(R=90, D=1.5, r1=False, obj='10%')),
             ('+ k 10', dict(R=90, D=1.5, r1=False, obj='10%', k=10)),
             ('+ 120 deg, 2 m', dict(R=120, D=2.0, r1=False, obj='10%', k=10)),
             ('+ k 20', dict(R=120, D=2.0, r1=False, obj='10%', k=20)),
             ('+ object rule off', dict(R=120, D=2.0, r1=False, obj='off', k=20)),
             ('+ 180 deg, k unlimited', dict(R=180, D=2.0, r1=False, obj='off', k=np.inf)),
             ('rule 1 kept, everything else as loose', dict(R=180, D=2.0, r1=True, obj='off', k=np.inf))]
    for label, change in steps:
        line(label, **dict(base, **change))

    # -- 3. per image: the partners that break the fewest current conditions, and which conditions those are
    surf = k0 > 5                      # the surfaces alone need k > 5
    objs = obj_area > al               # the objects / outside alone fail at 20%
    things_fail = ~(k20 <= 5)          # together they fail at k 5 (also when they share the 5% allowance)
    flags = np.stack([~rule1, rot > 60, dist > 1.015, things_fail & (surf | ~objs), things_fail & objs], 1)
    names = ['rule 1', 'angle > 60', 'distance > 1 m', 'surface k > 5', 'objects']
    n_v = flags.sum(1)
    order = np.lexsort((rot, k20, n_v, b))
    bo = b[order]
    first = np.r_[0, np.flatnonzero(np.diff(bo)) + 1]
    best1, best2 = order[first], order[first + 1]  # every image has >= 5 partners, so first + 1 is the same image
    assert np.all(b[best2] == b[best1])

    def pattern(i):
        return ' + '.join(n for n, f in zip(names, flags[i]) if f) or 'none'

    for label, need, pick in (('perfect 26: the best partner of the images with no legitimate pair', n_v[best1] > 0, best1),
                              ('perfect 52: the 2nd-best partner of the images with < 2 legitimate pairs', n_v[best2] > 0,
                               best2)):
        print(f'\n{label}: {need.sum():,} images; the conditions their partner breaks:')
        for p, v in collections.Counter(pattern(i) for i in pick[need]).most_common(12):
            print(f'  {v:6,d}  {p}')


if __name__ == '__main__':
    main()
