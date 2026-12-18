"""Linear depth and surface-normal probes on a frozen encoder (BEHAVIOR-1K view dataset, clean set).

The encoder is frozen. Each probe is one linear map from the last layer's patch tokens: BatchNorm (its running
statistics are fixed at test time) + a 1x1 conv, upsampled bilinearly from the patch grid to the 128 x 128 label map.
  depth:   predicts log depth in metres; L1 loss on pixels with geometry.
           Metrics: AbsRel, RMSE (m), delta1 = share of pixels with max(pred/gt, gt/pred) < 1.25 (per image, averaged).
  normals: predicts a camera-frame normal (x right, y up, z toward the camera), made unit length; loss 1 - cos.
           Metrics: mean / median angle (deg) and % of pixels within 11.25 / 22.5 / 30 deg (over all test pixels).
           Camera frame, because the dataset stores world-frame normals, and those depend on which way the camera
           faces, which one image cannot show.
Images are resized to the encoder's input size (bilinear; 128 -> 224 for the ImageNet models, as is for a model trained
on this dataset at 128) and ImageNet-normalized. Split by room, spread over buildings: the test rooms are
probes/test_rooms.json (split.py: about 10% of the rooms, one random room per building, copies of a room in scenes of
one building held out together). The pretraining runs on this dataset skip the same rooms. The first run converts the
clean set to arrays in probes/cache/ (~3.8 GB).
Features: the encoder is frozen and there is no augmentation, so it runs once per model, over every clean image, and its
patch tokens go to probes/cache/feat_<model>.npy (float16, which holds the encoder's bf16 outputs exactly). The heads
train on that file, so later epochs and later runs need no encoder. Sizes: dino_vits16 4.4 GB, dino_vits8 17.5 GB,
ijepa_vith14 19.1 GB, behavior_ijepa_vits8 and behavior_dino_vits8 5.7 GB each. Delete the file to recompute it (e.g. after rebuilding the image arrays).
GPU: the card is shared with a training job (up to ~7 GB), and a second process on it takes compute time from that job
even when memory is not short. This process caps its allocator at MAX_GPU_GB, runs the encoder in chunks of ENC_CHUNK
images, and refuses to start without that much free memory plus headroom.
Layout: the folder above this one holds dataset/ (the rendered data, not in the repository), branch_lib.py (or
data_generation/branch_lib.py), ijepa/ (the facebookresearch/ijepa code, for its ViT; without it, ijepa_action/, whose
encoder ViT is the same code) and the checkpoints in MODELS.
Usage: python linear_probe.py <model> [--epochs N]   -> probes/results/<model>.json, <model>_heads.pt
       python linear_probe.py <model> --smoke        2 full-size steps + a 128-image test; no cache, nothing written"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "data_generation"), os.path.join(ROOT, "ijepa"),  # branch_lib: either place
                os.path.join(ROOT, "ijepa_action")]  # src: ijepa/ first; the repository has only ijepa_action/
from branch_lib import quat_to_mat
import split
import src.models.vision_transformer as vit

DS = os.path.join(ROOT, "dataset")
CACHE, OUT = os.path.join(HERE, "cache"), os.path.join(HERE, "results")
SPLIT = os.path.join(HERE, "test_rooms.json")
MODELS = {  # name: (kind, checkpoint relative to the project folder, patch size, ViT width, input size)
    "dino_vits16": ("dino", "checkpoints/dino_v1/dino_deitsmall16_pretrain.pth", 16, "small", 224),
    "dino_vits8": ("dino", "checkpoints/dino_v1/dino_deitsmall8_pretrain.pth", 8, "small", 224),
    "ijepa_vith14": ("ijepa", "checkpoints/ijepa/IN1K-vit.h.14-300e.pth.tar", 14, "huge", 224),
    # our I-JEPA run on this dataset's RGB images (ijepa/configs/behavior_rgb_vits8_ep300.yaml), trained at 128 px.
    # jepa-latest is the state after epoch 300; jepa-ep300 is after epoch 299 (the upstream file names are off by one)
    "behavior_ijepa_vits8": ("ijepa", "ijepa_logs/behavior_rgb_vits8_ep300/jepa-latest.pth.tar", 8, "small", 128),
    # our DINO run on the same images, compute-matched to it (dino/run_behavior_rgb_vits8_ep97.sh); 0096 = epoch 97 of 97
    "behavior_dino_vits8": ("dino", "dino_logs/behavior_rgb_vits8_ep97/checkpoint0096.pth", 8, "small", 128),
    # the same two runs without the probe's test rooms (test_rooms.json): I-JEPA 50 epochs, DINO 16 = the same FLOPs
    "behavior_ijepa_vits8_ep50_split": ("ijepa", "ijepa_logs/behavior_rgb_vits8_ep50_split/jepa-latest.pth.tar", 8,
                                        "small", 128),
    "behavior_dino_vits8_ep16_split": ("dino", "dino_logs/behavior_rgb_vits8_ep16_split/checkpoint0015.pth", 8,
                                       "small", 128),
    # the action-conditioned I-JEPA (ijepa_action/configs/behavior_pairs_vits8_ep50_split.yaml): the 50-epoch run
    # above plus the action embedding and before/after pairs from ijepa_action/runs/same20_rot60_dist1_fb_single50.yaml
    "behavior_ijepa_action_vits8_ep50_split": ("ijepa", "ijepa_logs/behavior_pairs_vits8_ep50_split/jepa-latest.pth.tar",
                                               8, "small", 128),
    # the same with every image once alone (no action) and once as the before image of one pair, 25 epochs = the same
    # steps (ijepa_action/configs/behavior_pairs_each_image_vits8_ep25_split.yaml)
    "behavior_ijepa_action_each_image_vits8_ep25_split": (
        "ijepa", "ijepa_logs/behavior_pairs_each_image_vits8_ep25_split/jepa-latest.pth.tar", 8, "small", 128),
    # the same, with the pairs chosen on the measured rule (ijepa_action/runs/each_image_once_measured_single50.yaml)
    "behavior_ijepa_action_each_image_measured_vits8_ep25_split": (
        "ijepa", "ijepa_logs/behavior_pairs_each_image_measured_vits8_ep25_split/jepa-latest.pth.tar", 8, "small", 128),
    # every image once alone + every anchor's start paired with its own single moves (<= 60 deg, <= 1 m), 29 epochs
    # (ijepa_action/configs/behavior_pairs_start_to_move_vits8_ep29_split.yaml)
    "behavior_ijepa_action_start_to_move_vits8_ep29_split": (
        "ijepa", "ijepa_logs/behavior_pairs_start_to_move_vits8_ep29_split/jepa-latest.pth.tar", 8, "small", 128),
    # the same two set-ups with twice the epochs / FLOPs: the start-to-move run (58 epochs) and the single-image run
    # (100 epochs; ijepa/configs/behavior_rgb_vits8_ep100_split.yaml)
    "behavior_ijepa_action_start_to_move_vits8_ep58_split": (
        "ijepa", "ijepa_logs/behavior_pairs_start_to_move_vits8_ep58_split/jepa-latest.pth.tar", 8, "small", 128),
    "behavior_ijepa_vits8_ep100_split": ("ijepa", "ijepa_logs/behavior_rgb_vits8_ep100_split/jepa-latest.pth.tar", 8,
                                         "small", 128),
}
# overnight queue 2026-11-05 (ijepa_action/configs/behavior_pairs_<name>.yaml): perfect 26 / 52 = every base image as
# the context once / twice with its lowest-k partner(s) (ijepa_action/make_perfect_sets.py); init50 = continued from the
# single-image 50-epoch run; perfect 52 "ep25" / "ep50" = the owner's 50 / 100 epochs at 1x / 2x compute
MODELS.update({f"behavior_ijepa_action_{n}_vits8_{e}_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_{e}_split/jepa-latest.pth.tar", 8, "small", 128)
    for n, e in (("perfect26_init50", "ep50"), ("start_to_move_init50", "ep29"), ("perfect26", "ep50"),
                 ("perfect52", "ep25"), ("perfect26", "ep100"), ("perfect52", "ep50"))})
# earlier checkpoints of the same I-JEPA run, for a curve over training; jepa-ep<N> holds the state after epoch N - 1
MODELS.update({f"behavior_ijepa_vits8_ep{n}": ("ijepa", f"ijepa_logs/behavior_rgb_vits8_ep300/jepa-ep{n}.pth.tar", 8,
                                               "small", 128) for n in (50, 100, 150, 200, 250)})
# owner's run list 2026-11-06, lists B and C (STATUS.md section 5; ijepa_action/configs/behavior_pairs_<name>.yaml):
# continuations named by their stages in training cycles: img = single image, s2m = the 29-ep run's data (base images
# + safe pairs), p26 / p52 = perfect 26 / 52; e.g. chain_imgc1_s2mc1_p26c2 = queue run 2, then perfect 26 for 2 cycles
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for n in ("chain_imgc1_p26c1_p52c2", "chain_imgc1_s2mc1_p26c2", "chain_imgc1_s2mc1_p26c1",
              "chain_imgc1_s2mc1_p26c1_p52c1", "chain_imgc2_s2mc2", "chain_imgc2_s2mc2_p26c2", "chain_imgc2_p26c2",
              "chain_imgc2_p26c2_p52c2")})
# halfway checkpoints of two 2x runs (jepa-ep50 = after 49 of 100 epochs, before the LR has decayed), to compare with
# the separately trained 50-epoch runs: is a mid-run checkpoint the same as a shorter run?
MODELS.update({
    "behavior_ijepa_vits8_ep100_split_at49": (
        "ijepa", "ijepa_logs/behavior_rgb_vits8_ep100_split/jepa-ep50.pth.tar", 8, "small", 128),
    "behavior_ijepa_action_perfect26_vits8_ep100_split_at49": (
        "ijepa", "ijepa_logs/behavior_pairs_perfect26_vits8_ep100_split/jepa-ep50.pth.tar", 8, "small", 128),
})
# owner's 6-cycle runs on NYU HPC (hpc/README.md, hpc/configs/): single-image 300 ep, perfect 52 x 150 passes, base images
# + perfect 26 x 150 ep. jepa-target.pth.tar = {'target_encoder', 'epoch'} cut from the final jepa-latest on the cluster
MODELS.update({
    "behavior_ijepa_vits8_ep300_split": (
        "ijepa", "ijepa_logs/behavior_rgb_vits8_ep300_split/jepa-target.pth.tar", 8, "small", 128),
    "behavior_ijepa_action_perfect52_vits8_ep150_split": (
        "ijepa", "ijepa_logs/behavior_pairs_perfect52_vits8_ep150_split/jepa-target.pth.tar", 8, "small", 128),
    "behavior_ijepa_action_base_perfect26_vits8_ep150_split": (
        "ijepa", "ijepa_logs/behavior_pairs_base_perfect26_vits8_ep150_split/jepa-target.pth.tar", 8, "small", 128),
    # same_26 + multi_52 6 (100 ep), and the same with motion zeroed (data.zero_action)
    "behavior_ijepa_action_base_perfect52_vits8_ep100_split": (
        "ijepa", "ijepa_logs/behavior_pairs_base_perfect52_vits8_ep100_split/jepa-target.pth.tar", 8, "small", 128),
    "behavior_ijepa_action_base_perfect52_zeromotion_vits8_ep100_split": (
        "ijepa", "ijepa_logs/behavior_pairs_base_perfect52_zeromotion_vits8_ep100_split/jepa-target.pth.tar", 8, "small",
        128),
    # owner's 2026-11-08 HPC runs, 6 cycles from scratch: balanced104 6 (75 ep) and balanced267 6 (30 ep), each also
    # with motion zeroed (data.zero_action); configs in hpc/configs/
    "behavior_ijepa_action_balanced104_vits8_ep75_split": (
        "ijepa", "ijepa_logs/behavior_pairs_balanced104_vits8_ep75_split/jepa-target.pth.tar", 8, "small", 128),
    "behavior_ijepa_action_balanced104_zeromotion_vits8_ep75_split": (
        "ijepa", "ijepa_logs/behavior_pairs_balanced104_zeromotion_vits8_ep75_split/jepa-target.pth.tar", 8, "small",
        128),
    "behavior_ijepa_action_balanced267_vits8_ep30_split": (
        "ijepa", "ijepa_logs/behavior_pairs_balanced267_vits8_ep30_split/jepa-target.pth.tar", 8, "small", 128),
    "behavior_ijepa_action_balanced267_zeromotion_vits8_ep30_split": (
        "ijepa", "ijepa_logs/behavior_pairs_balanced267_zeromotion_vits8_ep30_split/jepa-target.pth.tar", 8, "small",
        128),
})
# owner's queue of nine (2026-11-06; ijepa_action/queue_2026-11-07.sh, configs in ijepa_action/configs/<folder>.yaml).
# Owner's notation: same_26 = base image set, single_19 = safe pairs, multi_26 = perfect 26; "," = new stage
MODELS.update({m: ("ijepa", f"ijepa_logs/{f}/jepa-latest.pth.tar", 8, "small", 128) for m, f in (
    ("behavior_ijepa_chain_imgc1_imgc1_vits8_split", "behavior_rgb_chain_imgc1_imgc1_vits8_split"),  # same_26 1, same_26 1
    ("behavior_ijepa_action_perfect26_init50_zeromotion_vits8_ep50_split",  # same_26 1, multi_26 1 (motion zeroed)
     "behavior_pairs_perfect26_init50_zeromotion_vits8_ep50_split"),
    ("behavior_ijepa_action_perfect26_init50_seed1_vits8_ep50_split",  # same_26 1, multi_26 1 (seed 1)
     "behavior_pairs_perfect26_init50_seed1_vits8_ep50_split"),
    ("behavior_ijepa_action_base_perfect26_vits8_ep25_split", "behavior_pairs_base_perfect26_vits8_ep25_split"),  # same_26 + multi_26 1
    ("behavior_ijepa_action_base_perfect26_vits8_ep50_split", "behavior_pairs_base_perfect26_vits8_ep50_split"),  # same_26 + multi_26 2
    ("behavior_ijepa_chain_imgc2_imgc2_vits8_split", "behavior_rgb_chain_imgc2_imgc2_vits8_split"),  # same_26 2, same_26 2
    ("behavior_ijepa_chain_imgc1_imgc1_imgc2_vits8_split",  # same_26 1, same_26 1, same_26 2
     "behavior_rgb_chain_imgc1_imgc1_imgc2_vits8_split"),
    ("behavior_ijepa_chain_imgc2_imgc2_imgc2_vits8_split",  # same_26 2, same_26 2, same_26 2
     "behavior_rgb_chain_imgc2_imgc2_imgc2_vits8_split"),
    ("behavior_ijepa_action_chain_imgc1_p26c1_s2mc1_vits8_split",  # same_26 1, multi_26 1, same_26 + single_19 1
     "behavior_pairs_chain_imgc1_p26c1_s2mc1_vits8_split"),
)})
# owner's batch after the nine (2026-11-06; ijepa_action/queue_2026-11-07b.sh). Schedule controls, same_26 1 trained
# with ijepa/ (ijepa/configs/<folder>.yaml), each with one part of the wind-down switched off
MODELS.update({f"behavior_ijepa_vits8_ep50_split_{t}": (
    "ijepa", f"ijepa_logs/behavior_rgb_vits8_ep50_split_{t}/jepa-latest.pth.tar", 8, "small", 128)
    for t in ("flatlr", "flatwdema", "warmup14", "flatall")})
# motion zeroed (data.zero_action), each a copy of the run it is compared with (ijepa_action/configs/<folder>.yaml)
MODELS.update({m: ("ijepa", f"ijepa_logs/{f}/jepa-latest.pth.tar", 8, "small", 128) for m, f in (
    ("behavior_ijepa_action_start_to_move_zeromotion_vits8_ep29_split",  # same_26 + single_19 1 (zeroed)
     "behavior_pairs_start_to_move_zeromotion_vits8_ep29_split"),
    ("behavior_ijepa_action_base_perfect26_zeromotion_vits8_ep25_split",  # same_26 + multi_26 1 (zeroed)
     "behavior_pairs_base_perfect26_zeromotion_vits8_ep25_split"),
    ("behavior_ijepa_action_perfect52_zeromotion_vits8_ep25_split",  # multi_52 1 (zeroed)
     "behavior_pairs_perfect52_zeromotion_vits8_ep25_split"),
    ("behavior_ijepa_action_start_to_move_init50_zeromotion_vits8_ep29_split",  # same_26 1, same_26 + single_19 1 (zeroed)
     "behavior_pairs_start_to_move_init50_zeromotion_vits8_ep29_split"),
    ("behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_zeromotion_vits8_split",  # ..., multi_26 1 (zeroed)
     "behavior_pairs_chain_imgc1_s2mc1_p26c1_zeromotion_vits8_split"),
    ("behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_p52c1_zeromotion_vits8_split",  # ..., multi_52 1 (zeroed): B3's copy
     "behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_zeromotion_vits8_split"),
    ("behavior_ijepa_action_chain_imgc1_p26c1_p52c2_zeromotion_vits8_split",  # same_26 1, multi_26 1, multi_52 2 (zeroed)
     "behavior_pairs_chain_imgc1_p26c1_p52c2_zeromotion_vits8_split"),
)})
# owner's run 2026-11-07 (ijepa_action/queue_2026-11-07c.sh): same_26 2, same_26 + multi_26 2, same_26 + multi_52 2;
# sm26 / sm52 = same_26 + multi_26 / same_26 + multi_52 (runs/pairs/base_perfect26.npz / base_perfect52.npz)
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for n in ("chain_imgc2_sm26c2", "chain_imgc2_sm26c2_sm52c2")})
# owner's queue 2026-11-08 (ijepa_action/queue_2026-11-08.sh): runs with balanced104 (runs/pairs/balanced104.npz);
# b104 = balanced104. chain_imgc1_b104c1 = same_26 1, balanced104 1; balanced104_vits8_ep25 = balanced104 2 from scratch
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for n in ("chain_imgc1_s2mc1_p26c1_p52c1_b104c2", "chain_imgc2_s2mc2_b104c2", "chain_imgc2_p26c2_b104c2",
              "chain_imgc1_b104c1", "chain_imgc1_p26c1_b104c2", "chain_imgc1_s2mc1_b104c2", "chain_imgc2_b104c2")})
MODELS["behavior_ijepa_action_balanced104_vits8_ep25_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_balanced104_vits8_ep25_split/jepa-latest.pth.tar", 8, "small", 128)
MODELS["behavior_ijepa_action_balanced104_vits8_ep12_split"] = (  # balanced104 1 from scratch
    "ijepa", "ijepa_logs/behavior_pairs_balanced104_vits8_ep12_split/jepa-latest.pth.tar", 8, "small", 128)
# owner's request 2026-11-08 (ijepa_action/queue_2026-11-08c.sh): 2 cycles of balanced267 (runs/pairs/balanced267.npz)
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for n in ("chain_imgc1_s2mc1_p26c1_p52c1_b267c2", "chain_imgc2_s2mc2_b267c2")})
# owner's request 2026-11-08 (ijepa_action/queue_2026-11-08d.sh): more balanced104 / balanced267 runs and stages
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for n in ("chain_imgc1_s2mc1_p26c1_p52c1_b104c1", "chain_imgc1_s2mc1_p26c1_p52c1_b104c1_b267c1",
              "chain_imgc1_p26c1_p52c1", "chain_imgc1_p26c1_p52c1_b104c1", "chain_imgc1_p26c1_p52c1_b104c1_b267c2",
              "chain_imgc2_b267c2", "chain_imgc1_s2mc1_b267c2", "chain_imgc2_b104c2_b267c2", "chain_imgc2_p26c2_b267c2")})
MODELS.update({f"behavior_ijepa_action_balanced267_vits8_ep{e}_split": (  # balanced267 2 / 1 from scratch
    "ijepa", f"ijepa_logs/behavior_pairs_balanced267_vits8_ep{e}_split/jepa-latest.pth.tar", 8, "small", 128)
    for e in (10, 5)})
# owner's request 2026-11-08 ~22:00 (ijepa_action/queue_2026-11-08e.sh)
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for n in ("chain_imgc1_p26c1_b104c1", "chain_imgc1_p26c1_b104c1_b267c1", "chain_imgc1_p52c1")})
# owner's request 2026-11-09 (ijepa_action/queue_2026-11-09.sh)
MODELS["behavior_ijepa_action_chain_imgc1_p26c1_b104c2_b267c2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_p26c1_b104c2_b267c2_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# owner's NYU HPC request 2026-11-09 (hpc/configs/): same-data restarts X 2, X 2 and X 2, X 2, X 2 from the local X 2,
# X = p26 / p52 / b104 / b267 (multi_26 / multi_52 / balanced104 / balanced267); jepa-target.pth.tar cut on the cluster
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-target.pth.tar", 8, "small", 128)
    for x in ("p26", "p52", "b104", "b267") for n in (f"chain_{x}c2_{x}c2", f"chain_{x}c2_{x}c2_{x}c2")})
# owner's request 2026-11-09 (ijepa_action/queue_2026-11-09_x4.sh): a fourth same-data stage, X 2, X 2, X 2, X 2, trained
# locally from each third stage (same_26: local; the others: HPC, cut to jepa-weights.pth.tar)
MODELS["behavior_ijepa_chain_imgc2_imgc2_imgc2_imgc2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_rgb_chain_imgc2_imgc2_imgc2_imgc2_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
MODELS.update({f"behavior_ijepa_action_chain_{x}c2_{x}c2_{x}c2_{x}c2_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_chain_{x}c2_{x}c2_{x}c2_{x}c2_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for x in ("p26", "p52", "b104", "b267")})
# owner's request 2026-11-11 (ijepa_action/queue_2026-11-11.sh): same_26 1, multi_26 1, multi_52 1, balanced104 1, then
# balanced104 1 or balanced267 1
MODELS.update({f"behavior_ijepa_action_{n}_vits8_split": (
    "ijepa", f"ijepa_logs/behavior_pairs_{n}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
    for n in ("chain_imgc1_p26c1_p52c1_b104c1_b104c1", "chain_imgc1_p26c1_p52c1_b104c1_b267c1")})
# owner's request 2026-11-11 (ijepa_action/queue_2026-11-11b.sh): same_26 1, same_26 + single_19 1, multi_26 1,
# multi_52 1, balanced104 2, balanced267 2
MODELS["behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b267c2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b267c2_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# owner's request 2026-11-11 (ijepa_action/queue_2026-11-11c.sh): ..., balanced104 2, balanced104 2
MODELS["behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b104c2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_s2mc1_p26c1_p52c1_b104c2_b104c2_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# owner's request 2026-11-18 (ijepa_action/queue_2026-11-18.sh): same_26 1, same_26 + single_19 1, balanced104 2,
# balanced267 2
MODELS["behavior_ijepa_action_chain_imgc1_s2mc1_b104c2_b267c2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_s2mc1_b104c2_b267c2_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# owner's request 2026-11-19 (ijepa_action/queue_2026-11-19.sh), two 8-cycle ablations:
# same_26 2, same_26 + single_19 2, balanced104 2, balanced267 2
MODELS["behavior_ijepa_action_chain_imgc2_s2mc2_b104c2_b267c2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc2_s2mc2_b104c2_b267c2_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# same_26 1, same_26 + single_19 1, multi_26 1, balanced104 3 (6-cycle stage of the next one)
MODELS["behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_b104c3_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_s2mc1_p26c1_b104c3_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# same_26 1, same_26 + single_19 1, multi_26 1, balanced104 3, balanced267 2
MODELS["behavior_ijepa_action_chain_imgc1_s2mc1_p26c1_b104c3_b267c2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_s2mc1_p26c1_b104c3_b267c2_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# owner's request 2026-11-19 (ijepa_action/queue_2026-11-19b.sh), 8-cycle ablation 3:
# same_26 1, same_26 + single_19 1, balanced104 4 (6-cycle stage of the next one)
MODELS["behavior_ijepa_action_chain_imgc1_s2mc1_b104c4_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_s2mc1_b104c4_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# same_26 1, same_26 + single_19 1, balanced104 4, balanced267 2
MODELS["behavior_ijepa_action_chain_imgc1_s2mc1_b104c4_b267c2_vits8_split"] = (
    "ijepa", "ijepa_logs/behavior_pairs_chain_imgc1_s2mc1_b104c4_b267c2_vits8_split/jepa-latest.pth.tar",
    8, "small", 128)
# owner's request 2026-11-19 (ijepa_action/queue_2026-11-19c.sh), ablations 4 and 5 (7 cycles each):
# same_26 1, same_26 + single_19 1, balanced104 2, balanced267 2 with one more same_26 cycle, then with one more
# same_26 + single_19 cycle; every stage is probed
for _s in ["imgc2_s2mc1", "imgc2_s2mc1_b104c2", "imgc2_s2mc1_b104c2_b267c2",
           "imgc1_s2mc2", "imgc1_s2mc2_b104c2", "imgc1_s2mc2_b104c2_b267c2",
           # 2026-11-19 (queue d): one cycle appended to same_26 1, same_26 + single_19 1, balanced104 2, balanced267 2
           "imgc1_s2mc1_b104c2_b267c2_imgc1", "imgc1_s2mc1_b104c2_b267c2_s2mc1",
           # 2026-11-20 (queue e): same_26 + single_19 mixed into every later stage (s2mb104 = same_26 + single_19 +
           # balanced104, s2mb267 = ... + balanced267, s2mp26 = ... + multi_26)
           "imgc1_s2mc1_s2mb104c2", "imgc1_s2mc1_s2mb104c2_s2mb267c2",
           "imgc1_s2mc1_s2mp26c1", "imgc1_s2mc1_s2mp26c1_s2mb104c3", "imgc1_s2mc1_s2mp26c1_s2mb104c3_s2mb267c2"]:
    MODELS[f"behavior_ijepa_action_chain_{_s}_vits8_split"] = (
        "ijepa", f"ijepa_logs/behavior_pairs_chain_{_s}_vits8_split/jepa-latest.pth.tar", 8, "small", 128)
S = 128  # label maps
B, LR, WD = 64, 1e-3, 1e-4
ENC_CHUNK = 32
# the GPU is shared with a training job; past ~10.5 GB in use in total, Windows silently spills VRAM to system RAM
# (~5x slower for everyone) instead of failing, so this process stays small and checks for room before it starts
MAX_GPU_GB, HEADROOM_GB = 2.5, 1.5
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def clean_rows(scene):
    flags = json.load(open(os.path.join(DS, "quality_flags.json")))
    rows = [json.loads(l) for l in open(os.path.join(DS, scene, "index.jsonl")) if l.strip()]
    return [r for r in rows if f"{scene}/{r['room']}" not in flags["rooms"]
            and f"{scene}/{r['room']}/{r['anchor']}" not in flags["anchors"]]


def load_scene(scene, limit=None):
    """Clean images of one scene -> (rows, rgb uint8, depth uint16 mm, camera-frame normals int8 = round(n * 127),
    [pixels with a normal, of those facing the camera]). Pixels without geometry get depth 0 and normal (0, 0, 0)."""
    rows = clean_rows(scene)[:limit]
    rgb = np.zeros((len(rows), S, S, 3), np.uint8)
    dep = np.zeros((len(rows), S, S), np.uint16)
    nor = np.zeros((len(rows), S, S, 3), np.int8)
    facing = [0, 0]
    for i, r in enumerate(rows):
        b = os.path.join(DS, scene, r["room"], r["stem"])
        m = json.load(open(b + ".json"))
        rgb[i] = np.array(Image.open(b + ".rgb.png").convert("RGB"))
        dep[i] = np.array(Image.open(b + ".depth.png"))  # 16-bit PNG -> uint16
        png = np.array(Image.open(b + ".normal.png").convert("RGB"))
        n = (png.astype(np.float32) / 127.5 - 1) @ quat_to_mat(m["quat_xyzw"])  # R maps camera to world: n_cam = R^T n
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
        ok = (dep[i] > 0) & png.any(-1)
        nor[i] = np.where(ok[..., None], np.round(n * 127), 0).astype(np.int8)
        K = np.array(m["K"])  # check: a visible surface faces the camera, i.e. its normal is against the viewing ray
        v, u = np.mgrid[:S, :S] + 0.5
        ray = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones((S, S))], -1)
        facing[0] += int(ok.sum())
        facing[1] += int(((n * ray).sum(-1) < 0)[ok].sum())
    return rows, rgb, dep, nor, facing


def build_cache():
    scenes = sorted(s for s in os.listdir(DS) if os.path.isfile(os.path.join(DS, s, "index.jsonl")))
    n = sum(len(clean_rows(s)) for s in scenes)
    os.makedirs(CACHE, exist_ok=True)
    mm = {k: np.lib.format.open_memmap(os.path.join(CACHE, f"{k}.npy.tmp"), "w+", dt, (n, *shp)) for k, dt, shp in
          [("rgb", np.uint8, (S, S, 3)), ("depth", np.uint16, (S, S)), ("normal", np.int8, (S, S, 3))]}
    index, facing, i = [], [0, 0], 0
    with Pool(6) as pool:
        for scene, (rows, rgb, dep, nor, fc) in zip(scenes, pool.imap(load_scene, scenes)):
            j = i + len(rows)
            mm["rgb"][i:j], mm["depth"][i:j], mm["normal"][i:j] = rgb, dep, nor
            index += [{"scene": scene, "room": r["room"], "stem": r["stem"]} for r in rows]
            facing = [facing[0] + fc[0], facing[1] + fc[1]]
            i = j
            print(f"cache: {scene} {len(rows)} images", flush=True)
    for k, a in mm.items():
        a.flush()
        del a
    mm.clear()
    for k in ("rgb", "depth", "normal"):
        os.replace(os.path.join(CACHE, f"{k}.npy.tmp"), os.path.join(CACHE, f"{k}.npy"))
    json.dump(index, open(os.path.join(CACHE, "index.json"), "w"))
    print(f"cache: {n} images; normals facing the camera: {100 * facing[1] / facing[0]:.2f}% of pixels")


def load_data(smoke):
    """-> arrays {rgb, depth, normal}, train indices, test indices, test rooms ("scene/room")."""
    if smoke:  # 2 batches from one scene to train on, 2 from another to test on, straight from the PNGs
        parts = [load_scene(s, 2 * B) for s in ("Rs_int", "Beechwood_0_int")]
        arrs = {k: np.concatenate([p[i] for p in parts]) for i, k in [(1, "rgb"), (2, "depth"), (3, "normal")]}
        facing = [sum(p[4][i] for p in parts) for i in (0, 1)]
        print(f"smoke: normals facing the camera: {100 * facing[1] / facing[0]:.2f}% of pixels")
        n = len(parts[0][0])
        return arrs, np.arange(n), np.arange(n, len(arrs["rgb"])), ["Beechwood_0_int (smoke)"]
    if not os.path.exists(os.path.join(CACHE, "index.json")):
        build_cache()
    arrs = {k: np.load(os.path.join(CACHE, f"{k}.npy"), mmap_mode="r") for k in ("rgb", "depth", "normal")}
    room = np.array([f"{r['scene']}/{r['room']}" for r in json.load(open(os.path.join(CACHE, "index.json")))])
    test_rooms = json.load(open(SPLIT))
    if test_rooms != split.pick(set(room)):
        sys.exit(f"{SPLIT} does not match buildings.json and the cached image list: run split.py again")
    test = np.isin(room, test_rooms)
    return arrs, np.nonzero(~test)[0], np.nonzero(test)[0], test_rooms


class DinoViT(nn.Module):
    """DINO v1 backbone: the I-JEPA repo's ViT blocks plus a [cls] token and learned position embeddings, so the
    released state dict loads as is. Returns the patch tokens (the [cls] token is dropped)."""

    def __init__(self, patch, width, res):
        super().__init__()
        base = getattr(vit, f"vit_{width}")(patch_size=patch, img_size=[res])
        self.patch_embed, self.blocks, self.norm = base.patch_embed, base.blocks, base.norm
        self.embed_dim = base.embed_dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, base.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, base.patch_embed.num_patches + 1, base.embed_dim))

    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 1:]


def load_encoder(name):
    kind, ckpt, patch, width, res = MODELS[name]
    # DINO training checkpoints also store the run's args and numpy scalars
    safe = [argparse.Namespace, np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64)), type(np.dtype(np.int64))]
    with torch.serialization.safe_globals(safe):
        sd = torch.load(os.path.join(ROOT, ckpt), map_location="cpu", weights_only=True, mmap=True)
    if kind == "ijepa":  # the target (EMA) encoder, the one the I-JEPA paper evaluates
        enc = getattr(vit, f"vit_{width}")(patch_size=patch, img_size=[res])
        sd = {k.removeprefix("module."): v for k, v in sd["target_encoder"].items()}
    else:
        enc = DinoViT(patch, width, res)
        if "teacher" in sd:  # a DINO training checkpoint: the teacher's backbone, the one DINO's own evaluations use
            sd = {k.removeprefix("backbone."): v for k, v in sd["teacher"].items() if k.startswith("backbone.")}
    enc.load_state_dict(sd)
    return enc.to(torch.bfloat16).cuda().eval().requires_grad_(False)


class Probe(nn.Module):
    """Linear at test time: BatchNorm with its running statistics, then a 1x1 conv, upsampled bilinearly to 128 x 128."""

    def __init__(self, dim, out):
        super().__init__()
        self.bn, self.conv = nn.BatchNorm2d(dim), nn.Conv2d(dim, out, 1)

    def forward(self, f):
        return F.interpolate(self.conv(self.bn(f)), size=(S, S), mode="bilinear", align_corners=False)


@torch.no_grad()
def extract(enc, rgb, res, out):
    """Encoder patch tokens of every image: uint8 [N,S,S,3] -> out [N, tokens, D] float16, B images at a time."""
    for i in range(0, len(rgb), B):
        x = torch.from_numpy(np.array(rgb[i:i + B])).cuda().permute(0, 3, 1, 2).float() / 255
        if res != S:
            x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
        x = ((x - MEAN.cuda()) / STD.cuda()).to(torch.bfloat16)
        t = torch.cat([enc(c) for c in x.split(ENC_CHUNK)]).half()
        if not torch.isfinite(t).all():
            sys.exit(f"non-finite encoder output (or beyond float16 range) in images {i}-{i + len(t) - 1}")
        out[i:i + len(t)] = t.cpu().numpy()
        if i // B % 50 == 0:
            print(f"features: {i}/{len(rgb)} images", flush=True)


def load_features(name, rgb, smoke):
    """-> patch tokens of every image, [N, tokens, D] float16: a memmap of probes/cache/feat_<name>.npy, which is
    written first if missing (with --smoke: computed in memory, nothing written)."""
    path = os.path.join(CACHE, f"feat_{name}.npy")
    if not smoke and os.path.exists(path):
        f = np.load(path, mmap_mode="r")
        if len(f) != len(rgb):
            sys.exit(f"{path} has {len(f)} images, the image arrays {len(rgb)}: delete it to recompute.")
        print(f"features: {f.shape} from {path}", flush=True)
        return f
    t0 = time.time()
    enc = load_encoder(name)
    shape = (len(rgb), enc.patch_embed.num_patches, enc.embed_dim)
    out = np.empty(shape, np.float16) if smoke else np.lib.format.open_memmap(path + ".tmp", "w+", np.float16, shape)
    extract(enc, rgb, MODELS[name][4], out)
    del enc
    torch.cuda.empty_cache()
    print(f"features: {shape} in {(time.time() - t0) / 60:.1f} min", flush=True)
    if smoke:
        return out
    out.flush()
    del out
    os.replace(path + ".tmp", path)
    return np.load(path, mmap_mode="r")


def batch(arrs, feats, idx):
    """-> patch-token grid [B,D,g,g], depth in m [B,S,S], normals [B,3,S,S] (float32 on the GPU; normals 0 where
    there is no geometry)."""
    idx = np.sort(idx)
    t = torch.from_numpy(feats[idx]).cuda().float()
    g = int(round(t.shape[1] ** 0.5))
    dep = torch.from_numpy(arrs["depth"][idx].astype(np.float32)).cuda() / 1000
    nor = torch.from_numpy(arrs["normal"][idx].astype(np.float32)).cuda().permute(0, 3, 1, 2) / 127
    return t.transpose(1, 2).reshape(len(t), -1, g, g), dep, nor


def masks(dep, nor):
    ok = dep > 0
    return ok, ok & (nor.abs().sum(1) > 0)


def train(probes, arrs, feats, idx, epochs):
    opt = torch.optim.AdamW(probes.parameters(), lr=LR, weight_decay=WD)
    steps = epochs * max(len(idx) // B, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng, t0 = np.random.RandomState(0), time.time()
    probes.train()
    for ep in range(epochs):
        perm, tot = rng.permutation(idx), np.zeros(2)
        for i in range(0, max(len(perm) - B + 1, 1), B):
            f, dep, nor = batch(arrs, feats, perm[i:i + B])
            ok, okn = masks(dep, nor)
            ld = (probes["depth"](f)[:, 0] - dep.clamp(min=1e-3).log()).abs()[ok].mean()
            ln = (1 - (F.normalize(probes["normal"](f), dim=1) * F.normalize(nor, dim=1)).sum(1))[okn].mean()
            opt.zero_grad(set_to_none=True)
            (ld + ln).backward()
            opt.step()
            sched.step()
            tot += [ld.item(), ln.item()]
        n = max(len(perm) // B, 1)
        print(f"epoch {ep + 1}/{epochs}: depth L1(log) {tot[0] / n:.4f}  normal 1-cos {tot[1] / n:.4f}  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)


@torch.no_grad()
def evaluate(probes, arrs, feats, idx):
    probes.eval()
    absrel, rmse, d1 = [], [], []
    ang_sum, n_px, within = 0.0, 0, np.zeros(3)
    hist = torch.zeros(1800, device="cuda")  # 0.1 deg bins, for the median
    for i in range(0, len(idx), B):
        f, dep, nor = batch(arrs, feats, idx[i:i + B])
        ok, okn = masks(dep, nor)
        p, g, w = probes["depth"](f)[:, 0].exp(), dep.clamp(min=1e-3), ok.float()
        npx = w.sum((1, 2))
        absrel += (((p - g).abs() / g * w).sum((1, 2)) / npx).tolist()
        rmse += (((p - g) ** 2 * w).sum((1, 2)) / npx).sqrt().tolist()
        d1 += (((torch.maximum(p / g, g / p) < 1.25).float() * w).sum((1, 2)) / npx).tolist()
        cos = (F.normalize(probes["normal"](f), dim=1) * F.normalize(nor, dim=1)).sum(1)
        a = torch.rad2deg(torch.acos(cos[okn].clamp(-1, 1)))
        ang_sum, n_px = ang_sum + a.sum().item(), n_px + a.numel()
        within += [(a < t).sum().item() for t in (11.25, 22.5, 30)]
        hist += torch.histc(a, bins=1800, min=0, max=180)
    median = (torch.searchsorted(hist.cumsum(0), hist.sum() / 2).item() + 0.5) / 10
    return {"depth": {"abs_rel": float(np.mean(absrel)), "rmse_m": float(np.mean(rmse)), "delta1": float(np.mean(d1))},
            "normal": {"mean_deg": ang_sum / n_px, "median_deg": median,
                       **{f"within_{t}_deg": within[k] / n_px for k, t in enumerate((11.25, 22.5, 30))}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    free, total = torch.cuda.mem_get_info()
    if free < (MAX_GPU_GB + HEADROOM_GB) * 2 ** 30:
        sys.exit(f"only {free / 2 ** 30:.1f} GB of GPU memory free; need {MAX_GPU_GB + HEADROOM_GB} GB. Not starting.")
    torch.cuda.set_per_process_memory_fraction(MAX_GPU_GB * 2 ** 30 / total)
    torch.manual_seed(0)
    arrs, tr, te, test_rooms = load_data(a.smoke)
    print(f"{a.model}: {len(tr)} train / {len(te)} test images; {len(test_rooms)} test rooms: {', '.join(test_rooms)}",
          flush=True)
    t0 = time.time()
    cached = not a.smoke and os.path.exists(os.path.join(CACHE, f"feat_{a.model}.npy"))
    feats = load_features(a.model, arrs["rgb"], a.smoke)
    dim = feats.shape[2]
    probes = nn.ModuleDict({"depth": Probe(dim, 1), "normal": Probe(dim, 3)}).cuda()
    train(probes, arrs, feats, tr, 1 if a.smoke else a.epochs)
    res = evaluate(probes, arrs, feats, te)
    print(json.dumps(res, indent=1))
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB reserved", flush=True)
    if a.smoke:
        return
    os.makedirs(OUT, exist_ok=True)
    res = {"model": a.model, "checkpoint": MODELS[a.model][1], "epochs": a.epochs, "train_images": len(tr),
           "test_images": len(te), "test_rooms": test_rooms, "features": "cached" if cached else "extracted",
           "minutes": round((time.time() - t0) / 60, 1), **res}
    json.dump(res, open(os.path.join(OUT, f"{a.model}.json"), "w"), indent=1)
    torch.save(probes.state_dict(), os.path.join(OUT, f"{a.model}_heads.pt"))
    print("wrote", os.path.join(OUT, f"{a.model}.json"))


if __name__ == "__main__":
    main()
