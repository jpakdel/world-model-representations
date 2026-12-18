"""Seeds 1-4 of every training run the report draft ("WM-representation learning.pdf", 2026-12-05) cites.
Owner, 2026-12-05: "I want to choose the subset of ablations referenced here and queue up 4 more seeds to be run on HPC".

Writes, for NYU HPC Cloud Bursting (/scratch/jjp9216/wm/):
  configs/<run>_seed<S>.yaml   the seed-0 config of each stage with only these changed: meta.seed = S, the cluster
                               paths, the run folder, and init_checkpoint = this seed's own previous stage on /scratch
                               (from-scratch stages: none). Nothing else (model, masks, LR, EMA, epochs, warmup, data)
                               changes.
  runs.txt                     the watcher's list: <short> <run> <time limit> <probe name> [<run it starts from>]
  seed_runs.json               per run: notation, seed, cycles, report group, base config, probe names (this seed and
                               the seed-0 one, for the comparison)
Every seed is a full re-run: from-scratch stages start from new weights (meta.seed sets the weights of every new layer,
crops, mask placement and sizes, example order), and each later stage starts from the same seed's previous stage.
Single-image stages (same_26) run with ijepa_action/ and data.dataset behavior_rgb, the same code as ijepa/ (STATUS.md,
queue of nine), because only ijepa_action/ has meta.seed.

Usage: python hpc/seeds/make_seed_runs.py [--skip-zeroed-six]
"""
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
W = "/scratch/jjp9216/wm"
SEEDS = (1, 2, 3, 4)
LIMIT = {1: "01:15:00", 2: "02:00:00", 6: "04:30:00"}  # time limit by cycles: ~0.5 h per cycle on an A100 + probe

# key, notation, base config (folder name of the seed-0 run), where its config is, the stage it starts from, cycles,
# group in the report. Base configs: "local" = ijepa_action/configs/, "hpc" = hpc/configs/, "rgb:<epochs>:<warmup>" =
# the ijepa_action same_26 config (behavior_rgb_chain_imgc1_imgc1) from scratch with that length.
RUNS = [
    # Fig. 2 / Section 5.1: one data set per run, 1 and 2 cycles in one schedule, 4-8 cycles as chained 2-cycle stages
    ("img1", "same_26 1", "behavior_rgb_vits8_ep50_split", "rgb:50:7", None, 1, "fig2"),
    ("img2", "same_26 2", "behavior_rgb_vits8_ep100_split", "rgb:100:14", None, 2, "fig2"),
    ("img22", "same_26 2, same_26 2", "behavior_rgb_chain_imgc2_imgc2_vits8_split", "local", "img2", 2, "fig2"),
    ("img222", "same_26 2, same_26 2, same_26 2", "behavior_rgb_chain_imgc2_imgc2_imgc2_vits8_split", "local", "img22", 2, "fig2"),
    ("img2222", "same_26 2, same_26 2, same_26 2, same_26 2", "behavior_rgb_chain_imgc2_imgc2_imgc2_imgc2_vits8_split", "local", "img222", 2, "fig2"),
    ("p26_1", "multi_26 1", "behavior_pairs_perfect26_vits8_ep50_split", "local", None, 1, "fig2"),
    ("p26_2", "multi_26 2", "behavior_pairs_perfect26_vits8_ep100_split", "local", None, 2, "fig2"),
    ("p26_22", "multi_26 2, multi_26 2", "behavior_pairs_chain_p26c2_p26c2_vits8_split", "hpc", "p26_2", 2, "fig2"),
    ("p26_222", "multi_26 2, multi_26 2, multi_26 2", "behavior_pairs_chain_p26c2_p26c2_p26c2_vits8_split", "hpc", "p26_22", 2, "fig2"),
    ("p26_2222", "multi_26 2, multi_26 2, multi_26 2, multi_26 2", "behavior_pairs_chain_p26c2_p26c2_p26c2_p26c2_vits8_split", "local", "p26_222", 2, "fig2"),
    ("p52_1", "multi_52 1", "behavior_pairs_perfect52_vits8_ep25_split", "local", None, 1, "fig2"),
    ("p52_2", "multi_52 2", "behavior_pairs_perfect52_vits8_ep50_split", "local", None, 2, "fig2"),
    ("p52_22", "multi_52 2, multi_52 2", "behavior_pairs_chain_p52c2_p52c2_vits8_split", "hpc", "p52_2", 2, "fig2"),
    ("p52_222", "multi_52 2, multi_52 2, multi_52 2", "behavior_pairs_chain_p52c2_p52c2_p52c2_vits8_split", "hpc", "p52_22", 2, "fig2"),
    ("p52_2222", "multi_52 2, multi_52 2, multi_52 2, multi_52 2", "behavior_pairs_chain_p52c2_p52c2_p52c2_p52c2_vits8_split", "local", "p52_222", 2, "fig2"),
    ("b104_1", "balanced104 1", "behavior_pairs_balanced104_vits8_ep12_split", "local", None, 1, "fig2"),
    ("b104_2", "balanced104 2", "behavior_pairs_balanced104_vits8_ep25_split", "local", None, 2, "fig2"),
    ("b104_22", "balanced104 2, balanced104 2", "behavior_pairs_chain_b104c2_b104c2_vits8_split", "hpc", "b104_2", 2, "fig2"),
    ("b104_222", "balanced104 2, balanced104 2, balanced104 2", "behavior_pairs_chain_b104c2_b104c2_b104c2_vits8_split", "hpc", "b104_22", 2, "fig2"),
    ("b104_2222", "balanced104 2, balanced104 2, balanced104 2, balanced104 2", "behavior_pairs_chain_b104c2_b104c2_b104c2_b104c2_vits8_split", "local", "b104_222", 2, "fig2"),
    ("b267_1", "balanced267 1", "behavior_pairs_balanced267_vits8_ep5_split", "local", None, 1, "fig2"),
    ("b267_2", "balanced267 2", "behavior_pairs_balanced267_vits8_ep10_split", "local", None, 2, "fig2"),
    ("b267_22", "balanced267 2, balanced267 2", "behavior_pairs_chain_b267c2_b267c2_vits8_split", "hpc", "b267_2", 2, "fig2"),
    ("b267_222", "balanced267 2, balanced267 2, balanced267 2", "behavior_pairs_chain_b267c2_b267c2_b267c2_vits8_split", "hpc", "b267_22", 2, "fig2"),
    ("b267_2222", "balanced267 2, balanced267 2, balanced267 2, balanced267 2", "behavior_pairs_chain_b267c2_b267c2_b267c2_b267c2_vits8_split", "local", "b267_222", 2, "fig2"),
    ("img6", "same_26 6", "behavior_rgb_vits8_ep300_split", "rgb:300:42", None, 6, "fig2_fig3_wm"),
    # Table 2: the same runs with and without the motion input
    ("b104_6", "balanced104 6", "behavior_pairs_balanced104_vits8_ep75_split", "hpc", None, 6, "table2_wm"),
    ("b104z_6", "balanced104 6 (motion zeroed)", "behavior_pairs_balanced104_zeromotion_vits8_ep75_split", "hpc", None, 6, "table2_zeroed_six"),
    ("b267_6", "balanced267 6", "behavior_pairs_balanced267_vits8_ep30_split", "hpc", None, 6, "table2"),
    ("b267z_6", "balanced267 6 (motion zeroed)", "behavior_pairs_balanced267_zeromotion_vits8_ep30_split", "hpc", None, 6, "table2_zeroed_six"),
    ("sm52_6", "same_26 + multi_52 6", "behavior_pairs_base_perfect52_vits8_ep100_split", "hpc", None, 6, "table2_sec5.2"),
    ("sm52z_6", "same_26 + multi_52 6 (motion zeroed)", "behavior_pairs_base_perfect52_zeromotion_vits8_ep100_split", "hpc", None, 6, "table2_zeroed_six"),
    ("img1p26", "same_26 1, multi_26 1", "behavior_pairs_perfect26_init50_vits8_ep50_split", "local", "img1", 1, "table2"),
    ("img1p26z", "same_26 1, multi_26 1 (motion zeroed)", "behavior_pairs_perfect26_init50_zeromotion_vits8_ep50_split", "local", "img1", 1, "table2"),
    # Table 3: the curriculum, stage by stage (its first stage is img1)
    ("cur2", "same_26 1, same_26 + single_19 1", "behavior_pairs_start_to_move_init50_vits8_ep29_split", "local", "img1", 1, "table3"),
    ("cur3", "same_26 1, same_26 + single_19 1, multi_26 1", "behavior_pairs_chain_imgc1_s2mc1_p26c1_vits8_split", "local", "cur2", 1, "table3"),
    ("cur4", "same_26 1, same_26 + single_19 1, multi_26 1, multi_52 1", "behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_vits8_split", "local", "cur3", 1, "table3"),
    ("cur6", "same_26 1, same_26 + single_19 1, multi_26 1, multi_52 1, balanced104 2", "behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_vits8_split", "local", "cur4", 2, "table3_wm"),
    ("cur8", "same_26 1, same_26 + single_19 1, multi_26 1, multi_52 1, balanced104 2, balanced267 2", "behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b267c2_vits8_split", "local", "cur6", 2, "table3_wm"),
    # Section 5.2: fewer, longer stages; the restart control; mixing in one schedule
    ("i2s2", "same_26 2, same_26 + single_19 2", "behavior_pairs_chain_imgc2_s2mc2_vits8_split", "local", "img2", 2, "sec5.2"),
    ("i2s2b", "same_26 2, same_26 + single_19 2, balanced104 2", "behavior_pairs_chain_imgc2_s2mc2_b104c2_vits8_split", "local", "i2s2", 2, "sec5.2"),
    ("i2p2", "same_26 2, multi_26 2", "behavior_pairs_chain_imgc2_p26c2_vits8_split", "local", "img2", 2, "sec5.2"),
    ("i2p2b", "same_26 2, multi_26 2, balanced104 2", "behavior_pairs_chain_imgc2_p26c2_b104c2_vits8_split", "local", "i2p2", 2, "sec5.2"),
    ("img11", "same_26 1, same_26 1", "behavior_rgb_chain_imgc1_imgc1_vits8_split", "local", "img1", 1, "sec5.2"),
    ("sm26_6", "same_26 + multi_26 6", "behavior_pairs_base_perfect26_vits8_ep150_split", "hpc", None, 6, "sec5.2"),
]


def seed0_probe_names():
    """run folder -> the seed-0 probe model name in probes/linear_probe.py"""
    sys.path.insert(0, os.path.join(ROOT, "probes"))
    import linear_probe as lp
    out = {}
    for name, v in lp.MODELS.items():
        m = re.search(r"ijepa_logs/([^/]+)/", v[1])
        if m:
            out.setdefault(m.group(1), name)
    return out


def base_config(base, where):
    if where.startswith("rgb:"):
        p = os.path.join(ROOT, "ijepa_action", "configs", "behavior_rgb_chain_imgc1_imgc1_vits8_split.yaml")
    elif where == "local":
        p = os.path.join(ROOT, "ijepa_action", "configs", base + ".yaml")
    else:
        p = os.path.join(ROOT, "hpc", "configs", base + ".yaml")
    return yaml.safe_load(open(p, encoding="utf-8")), p


def main():
    skip_zeroed = "--skip-zeroed-six" in sys.argv
    probe0 = seed0_probe_names()
    keys = {r[0]: r for r in RUNS}
    out_cfg = os.path.join(HERE, "configs")
    os.makedirs(out_cfg, exist_ok=True)
    lines, table = [], []
    for s in SEEDS:
        for key, notation, base, where, needs, cycles, group in RUNS:
            if skip_zeroed and group == "table2_zeroed_six":
                continue
            run = f"{base}_seed{s}"
            c, src = base_config(base, where)
            d, m, o = c["data"], c["meta"], c["optimization"]
            if where.startswith("rgb:"):
                _, ep, wu = where.split(":")
                o["epochs"], o["warmup"] = int(ep), float(wu) if "." in wu else int(wu)
                assert d["dataset"] == "behavior_rgb"
            d["exclude_rooms"] = f"{W}/data/test_rooms.json"
            d["root_path"] = "/tmp/jjp9216_wm/dataset"
            if d.get("pairs_file"):
                d["pairs_file"] = f"{W}/data/pairs/{os.path.basename(d['pairs_file'])}"
            c["logging"]["folder"] = f"/tmp/jjp9216_wm/runs/{run}/"
            m["seed"] = s
            m["load_checkpoint"] = False
            m["init_checkpoint"] = f"{W}/runs/{keys[needs][2]}_seed{s}/jepa-latest.pth.tar" if needs else None
            if (m.get("init_checkpoint") is None) != (needs is None):
                raise ValueError(run)
            p0 = probe0.get(base)
            if p0 is None:
                raise KeyError(f"no seed-0 probe model for {base}")
            probe = f"{p0}_seed{s}"
            head = (f"# Seed {s} of `{notation}` (report draft 2026-12-05; owner: \"queue up 4 more seeds to be run on HPC\").\n"
                    f"# Copied from {os.path.relpath(src, ROOT)}"
                    + (f" (from scratch, {o['epochs']} epochs, warmup {o['warmup']})" if where.startswith("rgb:") else "")
                    + f"; changed only: meta.seed {s}, cluster paths, run folder, init_checkpoint "
                    + (f"= this seed's `{keys[needs][1]}`." if needs else "none (from scratch).") + "\n")
            with open(os.path.join(out_cfg, run + ".yaml"), "w", encoding="utf-8", newline="\n") as f:
                f.write(head)
                yaml.safe_dump(c, f, sort_keys=False, default_flow_style=False, width=120)
            short = f"s{s}{key}"
            lines.append(f"{short} {run} {LIMIT[cycles]} {probe}" + (f" {keys[needs][2]}_seed{s}" if needs else ""))
            table.append({"short": short, "run": run, "seed": s, "notation": notation, "cycles": cycles,
                          "group": group, "base": base, "starts_from": f"{keys[needs][2]}_seed{s}" if needs else None,
                          "probe": probe, "probe_seed0": p0})
    with open(os.path.join(HERE, "runs.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    json.dump(table, open(os.path.join(HERE, "seed_runs.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    cyc = sum(r["cycles"] for r in table)
    print(f"{len(table)} runs ({len(table) // len(SEEDS)} per seed), {cyc} cycles ({cyc // len(SEEDS)} per seed)")


if __name__ == "__main__":
    main()
