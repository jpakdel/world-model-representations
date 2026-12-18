# World-model representations

Action-conditioned I-JEPA (ViT-S/8) trained on rendered BEHAVIOR-1K views, then tested with a linear depth / normal
probe and a world-model eval.

## Setup

- A CUDA GPU, Python 3 and PyTorch 2: `pip install torch torchvision numpy scipy opencv-python pillow pyyaml`
- Rendering the data also needs OmniGibson 3.9.3 (Isaac Sim 5.1) with the BEHAVIOR-1K assets.
- The data and checkpoints go inside the repo:

  ```
  dataset/          rendered images (step 1)
  ijepa_logs/       checkpoints (step 3)
  data_generation/  ijepa_action/  probes/  hpc/
  ```

- The configs and `ijepa_action/runs/*.yaml` still hold the paths of the machines the runs used (`A:/...` locally,
  `/scratch/...` and `/tmp/...` on HPC). Change them to yours first.

## 1. Render the dataset

```bash
cd data_generation
export OMNIGIBSON_DATA_PATH=<your OmniGibson data> OMNI_KIT_ACCEPT_EULA=YES OMNIGIBSON_HEADLESS=1 DS_OUT=../dataset
python run_dataset.py                 # 51 scenes, about 7.4 h on one RTX 4070 Super
cp quality_flags.json ../dataset/     # rooms and anchors left out of the clean set
```

Details are in `data_generation/DATASET.md`. The probe's test rooms are fixed in `probes/test_rooms.json`, and every
training run skips them.

## 2. Build the training pairs (CPU)

```bash
cd ijepa_action
python make_run_pairs.py runs/start_to_move_turn60_step1m.yaml        # same_26 + single_19
python foothold_pairs.py --rotation_deg 180 --distance_m 2
python foothold_conditions.py
python make_perfect_sets.py perfect26 perfect52 base_perfect26 base_perfect52   # multi_26, multi_52
python foothold_unlimited.py
python foothold_seen_k.py
python make_balanced_set.py --k 3 --rounds 40 --self_fill --balance owner         # balanced104
python make_balanced_set.py --k 3 --rounds 40 --self_fill --balance owner \
    --no_far_rule --axis_cap --size 266730 --name balanced267                      # balanced267
```

Everything is written to `ijepa_action/runs/pairs/`.

## 3. Train

```bash
cd ijepa_action
python main.py --fname configs/<config>.yaml --devices cuda:0
```

- `ijepa_action/configs/README.md` lists every run with its config and probe name.
- Set `logging.folder` to `ijepa_logs/<config name>/`; the probe reads `jepa-latest.pth.tar` from there. For the 17
  runs in `hpc/configs/` it reads `jepa-target.pth.tar` instead, so copy `jepa-latest.pth.tar` to that name (the probe
  uses only its target encoder).
- 1 cycle = 20,800 steps at batch 64.
- A run with several stages (e.g. `multi_26 2, multi_26 2`) trains one config per stage. Each stage's
  `meta.init_checkpoint` is the previous stage's `jepa-latest.pth.tar`.
- Other seeds: change `meta.seed`. `python hpc/seeds/make_seed_runs.py` writes the seed configs used on HPC.

## 4. Probe

```bash
python probes/linear_probe.py <probe name>
```

This writes `probes/results/<probe name>.json`: depth AbsRel, RMSE and δ1, and normal angle errors. The first run
caches the images in `probes/cache/` (about 3.8 GB), and each model's features (about 5.7 GB).

## 5. World-model eval

```bash
cd ijepa_action
python wm_eval_set.py                 # the test-room chains, once
python wm_train_eval.py --model <probe name> --label "<run>" --steps 19200 --eval_chains 4096 --plan_goals 1028 \
    --cem_samples 300 --cem_iters 10 --cem_elites 30 --out <folder>
```

Probe the model first (step 4): the eval reads its feature cache and probe heads. It trains the world-model
predictor on `balanced267.npz`. The longer eval and the seed scripts are in `ijepa_action/configs/README.md`.
