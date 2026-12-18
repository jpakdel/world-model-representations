"""Per-run means over seeds 0-2 of the original probe, as in REPORT_NOTES.md sections 2 and 3 (mean +- sample standard
deviation over seeds 0, 1 and 2; seed 3, where a run has it, is listed but not in the mean). compare_seeds.py gives the
noise thresholds (section 1.7) and the mean over every seed present.

Usage: python hpc/seeds/seed_means.py <results.json>
  <results.json>: {"<probe name>_seed<S>": [abs_rel, mean_deg, delta1], ...}, the seed results copied from
  /scratch/jjp9216/wm/seeds/probe_results/ (seed 0 is read from probes/results/<probe_seed0>.json).
  Writes seed_means.json next to <results.json> and prints one line per run.
"""
import json
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def main():
    resf = sys.argv[1]
    res = json.load(open(resf))
    runs = json.load(open(os.path.join(HERE, "seed_runs.json")))
    by = {}
    for r in runs:
        # total training cycles from the notation (seed_runs.json's "cycles" is the last stage's)
        total = sum(int(c) for c in re.findall(r" (\d+)(?=,|$| \()", r["notation"]))
        d = by.setdefault(r["probe_seed0"], {"notation": r["notation"], "cycles": total, "seeds": {}})
        if r["probe"] in res:
            d["seeds"][r["seed"]] = res[r["probe"]]
    out = {}
    for p0, d in by.items():
        j = json.load(open(os.path.join(ROOT, "probes", "results", p0 + ".json")))
        d["seeds"][0] = [j["depth"]["abs_rel"], j["normal"]["mean_deg"], j["depth"]["delta1"]]
        s012 = [d["seeds"][s] for s in (0, 1, 2) if s in d["seeds"]]
        row = {"notation": d["notation"], "cycles": d["cycles"], "n012": len(s012), "seeds": sorted(d["seeds"])}
        for k, name, sc in [(0, "absrel", 1), (1, "angle", 1), (2, "delta1", 100)]:
            v = [x[k] * sc for x in s012]
            row[name] = (st.mean(v), st.stdev(v) if len(v) > 1 else float("nan"))
            row[name + "_all"] = [round(d["seeds"][s][k] * sc, 4) for s in sorted(d["seeds"])]
        out[p0] = row
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(resf)), "seed_means.json"), "w"), indent=1)
    for p0, r in sorted(out.items(), key=lambda x: (x[1]["cycles"], x[1]["notation"])):
        print(f"{r['cycles']} | {r['notation'][:70]:<70} | n={r['n012']} seeds {r['seeds']} | "
              f"{r['absrel'][0]:.4f}+-{r['absrel'][1]:.4f} | {r['angle'][0]:.2f}+-{r['angle'][1]:.2f} | "
              f"{r['delta1'][0]:.1f}+-{r['delta1'][1]:.1f} | abs {r['absrel_all']} ang {r['angle_all']}")


if __name__ == "__main__":
    main()
