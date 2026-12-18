"""Seed runs against seed 0: per run, the original probe's AbsRel, mean normal angle and delta<1.25 for every seed that
has a result, then mean and spread (sample standard deviation, and min-max) over the seeds present.

Usage: python hpc/seeds/compare_seeds.py <results.json>
  <results.json>: {"<probe name>_seed<S>": [abs_rel, mean_deg, delta1], ...}, the seed results copied from
  /scratch/jjp9216/wm/seeds/probe_results/ (seed 0 is read from probes/results/<probe_seed0>.json).
"""
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def main():
    res = json.load(open(sys.argv[1]))
    runs = json.load(open(os.path.join(HERE, "seed_runs.json")))
    by_base = {}
    for r in runs:
        by_base.setdefault(r["probe_seed0"], {"notation": r["notation"], "seeds": {}})
        if r["probe"] in res:
            by_base[r["probe_seed0"]]["seeds"][r["seed"]] = res[r["probe"]]
    rows = []
    for p0, d in by_base.items():
        if not d["seeds"]:
            continue
        j = json.load(open(os.path.join(ROOT, "probes", "results", p0 + ".json")))
        d["seeds"][0] = [j["depth"]["abs_rel"], j["normal"]["mean_deg"], j["depth"]["delta1"]]
        rows.append((d["notation"], d["seeds"]))
    print(f"{'run':<62} seeds | AbsRel: seed0, others, mean +- sd [range] | angle (deg) same")
    diffs_a, diffs_n = [], []
    for notation, seeds in rows:
        a = {s: v[0] for s, v in sorted(seeds.items())}
        n = {s: v[1] for s, v in sorted(seeds.items())}
        others = [s for s in a if s]
        diffs_a += [abs(a[s] - a[0]) for s in others]
        diffs_n += [abs(n[s] - n[0]) for s in others]
        sd = lambda x: st.stdev(x) if len(x) > 1 else float("nan")
        av, nv = list(a.values()), list(n.values())
        print(f"{notation:<62} {len(a)} | {a[0]:.4f}, " + " ".join(f"s{s} {a[s]:.4f}" for s in others)
              + f", {st.mean(av):.4f} +- {sd(av):.4f} [{max(av) - min(av):.4f}] | {n[0]:.2f}, "
              + " ".join(f"s{s} {n[s]:.2f}" for s in others) + f", {st.mean(nv):.2f} +- {sd(nv):.2f} [{max(nv) - min(nv):.2f}]")
    if diffs_a:
        print(f"|seed S - seed 0| over {len(diffs_a)} pairs: AbsRel mean {st.mean(diffs_a):.4f}, max {max(diffs_a):.4f}; "
              f"angle mean {st.mean(diffs_n):.2f}, max {max(diffs_n):.2f}")
    # Spread: standard deviation over seeds within a run, pooled over runs (with two seeds = RMS difference / sqrt 2).
    # Thresholds: two single-seed runs 2 x sqrt(2) x spread (= 2 x RMS difference for pairs); two n-seed means
    # 2 x spread x sqrt(2 / n). REPORT_NOTES.md section 1.7.
    cycles = lambda notation: sum(int(c) for c in re.findall(r" (\d+)(?=,|$| \()", notation))
    for label, keep in [("all runs", lambda c: True), ("1-2 cycles", lambda c: c <= 2), ("3-8 cycles", lambda c: c >= 3)]:
        sel = [seeds for notation, seeds in rows if keep(cycles(notation)) and len(seeds) > 1]
        if not sel:
            continue
        out = []
        for k, name, scale in [(0, "AbsRel", 1), (1, "angle", 1), (2, "delta1 points", 100)]:
            ss = sum(sum((v[k] * scale - st.mean(x[k] * scale for x in s.values())) ** 2 for v in s.values()) for s in sel)
            df = sum(len(s) - 1 for s in sel)
            sp = math.sqrt(ss / df)
            out.append(f"{name} spread {sp:.4f}, single-seed threshold {2 * math.sqrt(2) * sp:.4f}, "
                       f"2-seed means {2 * sp:.4f}, 3-seed means {2 * sp * math.sqrt(2 / 3):.4f}, "
                       f"5-seed means {2 * sp * math.sqrt(2 / 5):.4f}")
        print(f"{label} ({len(sel)} runs, {df} df): " + "; ".join(out))


if __name__ == "__main__":
    main()
