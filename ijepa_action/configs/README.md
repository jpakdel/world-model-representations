# Training configs of the reported runs

The seed-0 config of every run in the report's results (REPORT_NOTES.md sections 2-4), exactly as it ran. Runs trained
on the local RTX 4070 Super are in `ijepa_action/configs/`; runs trained on NYU HPC are in `hpc/configs/`.

- **Run notation (the owner's):** data + training cycles. A comma starts a new stage, which restarts the schedule
  from the previous stage's weights (`meta.init_checkpoint`). A `+` mixes data sets in one stage. 1 cycle = 20,800
  steps at batch 64.
- **Data:** `same_26` = every training image alone, no motion; `single_19` = single-move pairs
  (`runs/start_to_move_turn60_step1m.yaml`, `make_run_pairs.py`); `multi_26` / `multi_52` = `make_perfect_sets.py`;
  `balanced104` / `balanced267` = `make_balanced_set.py`.
- **Paths** are those of the machine each run used (`A:/...` locally, `/scratch/...` on HPC). Before running
  elsewhere, set `data.root_path`, `data.exclude_rooms`, `data.pairs_file`, `logging.folder` and
  `meta.init_checkpoint`.
- **`same_26 1` and `same_26 2`, seed 0,** were trained with the unmodified I-JEPA code (`ijepa/`, not in this
  repository). `ijepa_action/` with `data.dataset: behavior_rgb` runs the same code path; their seeds 1-3 were trained
  that way.
- **Seeds:** "0-2" runs also have seeds 1 and 2, trained on NYU HPC from configs that
  `hpc/seeds/make_seed_runs.py` writes from these. Those configs change only `meta.seed`, the paths, and the starting
  stage, which is the same seed's previous stage. 18 runs also have seed 3.

## Commands

```bash
# train (from ijepa_action/)
python main.py --fname configs/<config>.yaml --devices cuda:0
# linear depth / normal probe -> probes/results/<probe model>.json and _heads.pt
python probes/linear_probe.py <probe model>
# world-model eval, section 4.2 / Table 4 (from ijepa_action/; eval set from wm_eval_set.py)
python wm_train_eval.py --model <probe model> --label "<run>" --steps 19200 --eval_chains 4096 --plan_goals 1028 \
    --cem_samples 300 --cem_iters 10 --cem_elites 30 --out <folder>
# longer eval, section 4.5: the larger set, one training run saved at five points, then each point evaluated
python wm_eval_set_large.py
python wm_train_eval.py --model <probe model> --label "<run>" --steps 48000 --eval_at 9600,19200,28800,38400,48000 \
    --warmup 960 --cooldown 960 --eval_set runs/pairs/wm_eval_test_rooms_large.npz --out <folder> --train_only
python wm_train_eval.py <the same arguments without --train_only> --eval_point <S> --eval_chains 20000 \
    --plan_goals 20000 --cem_samples 300 --cem_iters 10 --cem_elites 30
# seeds: configs, then the noise thresholds (section 1.7) and the three-seed means (sections 2-3)
python hpc/seeds/make_seed_runs.py
python hpc/seeds/compare_seeds.py <seed results.json>
python hpc/seeds/seed_means.py <seed results.json>
```

## Runs

| Run | Cycles | Seeds | Config | Probe model |
|---|---|---|---|---|
| `balanced104 1` | 1 | 0-2 | `ijepa_action/configs/behavior_pairs_balanced104_vits8_ep12_split.yaml` | `behavior_ijepa_action_balanced104_vits8_ep12_split` |
| `balanced267 1` | 1 | 0-2 | `ijepa_action/configs/behavior_pairs_balanced267_vits8_ep5_split.yaml` | `behavior_ijepa_action_balanced267_vits8_ep5_split` |
| `multi_26 1` | 1 | 0-2 | `ijepa_action/configs/behavior_pairs_perfect26_vits8_ep50_split.yaml` | `behavior_ijepa_action_perfect26_vits8_ep50_split` |
| `multi_52 1` | 1 | 0-2 | `ijepa_action/configs/behavior_pairs_perfect52_vits8_ep25_split.yaml` | `behavior_ijepa_action_perfect52_vits8_ep25_split` |
| `same_26 1` | 1 | 0-2 | `ijepa_action/configs/behavior_rgb_vits8_ep50_split.yaml` | `behavior_ijepa_vits8_ep50_split` |
| `balanced104 2` | 2 | 0-2 | `ijepa_action/configs/behavior_pairs_balanced104_vits8_ep25_split.yaml` | `behavior_ijepa_action_balanced104_vits8_ep25_split` |
| `balanced267 2` | 2 | 0-2 | `ijepa_action/configs/behavior_pairs_balanced267_vits8_ep10_split.yaml` | `behavior_ijepa_action_balanced267_vits8_ep10_split` |
| `multi_26 2` | 2 | 0-2 | `ijepa_action/configs/behavior_pairs_perfect26_vits8_ep100_split.yaml` | `behavior_ijepa_action_perfect26_vits8_ep100_split` |
| `multi_52 2` | 2 | 0-2 | `ijepa_action/configs/behavior_pairs_perfect52_vits8_ep50_split.yaml` | `behavior_ijepa_action_perfect52_vits8_ep50_split` |
| `same_26 1, multi_26 1` | 2 | 0-2 | `ijepa_action/configs/behavior_pairs_perfect26_init50_vits8_ep50_split.yaml` | `behavior_ijepa_action_perfect26_init50_vits8_ep50_split` |
| `same_26 1, multi_26 1 (motion zeroed)` | 2 | 0-2 | `ijepa_action/configs/behavior_pairs_perfect26_init50_zeromotion_vits8_ep50_split.yaml` | `behavior_ijepa_action_perfect26_init50_zeromotion_vits8_ep50_split` |
| `same_26 1, same_26 + single_19 1` | 2 | 0-2 | `ijepa_action/configs/behavior_pairs_start_to_move_init50_vits8_ep29_split.yaml` | `behavior_ijepa_action_start_to_move_init50_vits8_ep29_split` |
| `same_26 1, same_26 1` | 2 | 0-2 | `ijepa_action/configs/behavior_rgb_chain_imgc1_imgc1_vits8_split.yaml` | `behavior_ijepa_chain_imgc1_imgc1_vits8_split` |
| `same_26 2` | 2 | 0-2 | `ijepa_action/configs/behavior_rgb_vits8_ep100_split.yaml` | `behavior_ijepa_vits8_ep100_split` |
| `same_26 1, same_26 + single_19 1, multi_26 1` | 3 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc1_s2mc1_p26c1_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_vits8_split` |
| `balanced104 2, balanced104 2` | 4 | 0-2 | `hpc/configs/behavior_pairs_chain_b104c2_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_b104c2_b104c2_vits8_split` |
| `balanced267 2, balanced267 2` | 4 | 0-2 | `hpc/configs/behavior_pairs_chain_b267c2_b267c2_vits8_split.yaml` | `behavior_ijepa_action_chain_b267c2_b267c2_vits8_split` |
| `multi_26 2, multi_26 2` | 4 | 0-2 | `hpc/configs/behavior_pairs_chain_p26c2_p26c2_vits8_split.yaml` | `behavior_ijepa_action_chain_p26c2_p26c2_vits8_split` |
| `multi_52 2, multi_52 2` | 4 | 0-2 | `hpc/configs/behavior_pairs_chain_p52c2_p52c2_vits8_split.yaml` | `behavior_ijepa_action_chain_p52c2_p52c2_vits8_split` |
| `same_26 1, multi_26 1, balanced104 2` | 4 | 0 | `ijepa_action/configs/behavior_pairs_chain_imgc1_p26c1_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc1_p26c1_b104c2_vits8_split` |
| `same_26 1, same_26 + single_19 1, balanced104 2` | 4 | 0 | `ijepa_action/configs/behavior_pairs_chain_imgc1_s2mc1_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc1_s2mc1_b104c2_vits8_split` |
| `same_26 1, same_26 + single_19 1, multi_26 1, multi_52 1` | 4 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_p52c1_vits8_split` |
| `same_26 2, balanced104 2` | 4 | 0 | `ijepa_action/configs/behavior_pairs_chain_imgc2_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc2_b104c2_vits8_split` |
| `same_26 2, multi_26 2` | 4 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc2_p26c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc2_p26c2_vits8_split` |
| `same_26 2, same_26 + single_19 2` | 4 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc2_s2mc2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc2_s2mc2_vits8_split` |
| `same_26 2, same_26 2` | 4 | 0-2 | `ijepa_action/configs/behavior_rgb_chain_imgc2_imgc2_vits8_split.yaml` | `behavior_ijepa_chain_imgc2_imgc2_vits8_split` |
| `balanced104 2, balanced104 2, balanced104 2` | 6 | 0-2 | `hpc/configs/behavior_pairs_chain_b104c2_b104c2_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_b104c2_b104c2_b104c2_vits8_split` |
| `balanced104 6` | 6 | 0-2 | `hpc/configs/behavior_pairs_balanced104_vits8_ep75_split.yaml` | `behavior_ijepa_action_balanced104_vits8_ep75_split` |
| `balanced104 6 (motion zeroed)` | 6 | 0 | `hpc/configs/behavior_pairs_balanced104_zeromotion_vits8_ep75_split.yaml` | `behavior_ijepa_action_balanced104_zeromotion_vits8_ep75_split` |
| `balanced267 2, balanced267 2, balanced267 2` | 6 | 0-2 | `hpc/configs/behavior_pairs_chain_b267c2_b267c2_b267c2_vits8_split.yaml` | `behavior_ijepa_action_chain_b267c2_b267c2_b267c2_vits8_split` |
| `balanced267 6` | 6 | 0-2 | `hpc/configs/behavior_pairs_balanced267_vits8_ep30_split.yaml` | `behavior_ijepa_action_balanced267_vits8_ep30_split` |
| `balanced267 6 (motion zeroed)` | 6 | 0 | `hpc/configs/behavior_pairs_balanced267_zeromotion_vits8_ep30_split.yaml` | `behavior_ijepa_action_balanced267_zeromotion_vits8_ep30_split` |
| `multi_26 2, multi_26 2, multi_26 2` | 6 | 0-2 | `hpc/configs/behavior_pairs_chain_p26c2_p26c2_p26c2_vits8_split.yaml` | `behavior_ijepa_action_chain_p26c2_p26c2_p26c2_vits8_split` |
| `multi_52 2, multi_52 2, multi_52 2` | 6 | 0-2 | `hpc/configs/behavior_pairs_chain_p52c2_p52c2_p52c2_vits8_split.yaml` | `behavior_ijepa_action_chain_p52c2_p52c2_p52c2_vits8_split` |
| `multi_52 6` | 6 | 0 | `hpc/configs/behavior_pairs_perfect52_vits8_ep150_split.yaml` | `behavior_ijepa_action_perfect52_vits8_ep150_split` |
| `same_26 + multi_26 6` | 6 | 0-2 | `hpc/configs/behavior_pairs_base_perfect26_vits8_ep150_split.yaml` | `behavior_ijepa_action_base_perfect26_vits8_ep150_split` |
| `same_26 + multi_52 6` | 6 | 0-2 | `hpc/configs/behavior_pairs_base_perfect52_vits8_ep100_split.yaml` | `behavior_ijepa_action_base_perfect52_vits8_ep100_split` |
| `same_26 + multi_52 6 (motion zeroed)` | 6 | 0 | `hpc/configs/behavior_pairs_base_perfect52_zeromotion_vits8_ep100_split.yaml` | `behavior_ijepa_action_base_perfect52_zeromotion_vits8_ep100_split` |
| `same_26 1, same_26 + single_19 1, multi_26 1, multi_52 1, balanced104 2` | 6 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_vits8_split` |
| `same_26 2, balanced104 2, balanced267 2` | 6 | 0 | `ijepa_action/configs/behavior_pairs_chain_imgc2_b104c2_b267c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc2_b104c2_b267c2_vits8_split` |
| `same_26 2, multi_26 2, balanced104 2` | 6 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc2_p26c2_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc2_p26c2_b104c2_vits8_split` |
| `same_26 2, same_26 + single_19 2, balanced104 2` | 6 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc2_s2mc2_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc2_s2mc2_b104c2_vits8_split` |
| `same_26 2, same_26 2, same_26 2` | 6 | 0-2 | `ijepa_action/configs/behavior_rgb_chain_imgc2_imgc2_imgc2_vits8_split.yaml` | `behavior_ijepa_chain_imgc2_imgc2_imgc2_vits8_split` |
| `same_26 6` | 6 | 0-2 | `hpc/configs/behavior_rgb_vits8_ep300_split.yaml` | `behavior_ijepa_vits8_ep300_split` |
| `balanced104 2, balanced104 2, balanced104 2, balanced104 2` | 8 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_b104c2_b104c2_b104c2_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_b104c2_b104c2_b104c2_b104c2_vits8_split` |
| `balanced267 2, balanced267 2, balanced267 2, balanced267 2` | 8 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_b267c2_b267c2_b267c2_b267c2_vits8_split.yaml` | `behavior_ijepa_action_chain_b267c2_b267c2_b267c2_b267c2_vits8_split` |
| `multi_26 2, multi_26 2, multi_26 2, multi_26 2` | 8 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_p26c2_p26c2_p26c2_p26c2_vits8_split.yaml` | `behavior_ijepa_action_chain_p26c2_p26c2_p26c2_p26c2_vits8_split` |
| `multi_52 2, multi_52 2, multi_52 2, multi_52 2` | 8 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_p52c2_p52c2_p52c2_p52c2_vits8_split.yaml` | `behavior_ijepa_action_chain_p52c2_p52c2_p52c2_p52c2_vits8_split` |
| `same_26 1, same_26 + single_19 1, multi_26 1, multi_52 1, balanced104 2, balanced104 2` | 8 | 0 | `ijepa_action/configs/behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b104c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b104c2_vits8_split` |
| `same_26 1, same_26 + single_19 1, multi_26 1, multi_52 1, balanced104 2, balanced267 2` | 8 | 0-2 | `ijepa_action/configs/behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b267c2_vits8_split.yaml` | `behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b267c2_vits8_split` |
| `same_26 2, same_26 2, same_26 2, same_26 2` | 8 | 0-2 | `ijepa_action/configs/behavior_rgb_chain_imgc2_imgc2_imgc2_imgc2_vits8_split.yaml` | `behavior_ijepa_chain_imgc2_imgc2_imgc2_imgc2_vits8_split` |
