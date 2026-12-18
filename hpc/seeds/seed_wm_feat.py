"""Feature file for the world-model eval of one finished seed run on NYU HPC (owner's request 2026-12-06: "i also need
multiple seeds done for the action conditioned eval" ... "queue it on hpc"). The target encoder of
$SEED_RUNS/<run>/jepa-latest.pth.tar through linear_probe.py's load_data / load_features (unchanged; the same steps as
seed_probe.py and as the local feature-cache build of ijepa_action/queue_wm_2026-11-10c.sh). The probe's image arrays
and index.json are copied to $SEED_LOCAL/cache (node-local /dev/shm; wm_train_eval.py reads index.json, depth.npy and
normal.npy there via WM_CACHE) and feat_<probe>.npy is written to $SEED_LOCAL.

Usage: SEED_LOCAL=/dev/shm/... seed_wm_feat.py <run> <probe name>
"""
import os
import shutil
import sys
import tempfile
import time

PROBES = os.environ.get("SEED_PROBES", "/scratch/jjp9216/wm/lin4/probes")
RUNS = os.environ.get("SEED_RUNS", "/scratch/jjp9216/wm/runs")
os.environ.setdefault("LOCALAPPDATA", tempfile.gettempdir())
sys.path.insert(0, PROBES)
import torch  # noqa: E402

import linear_probe as lp  # noqa: E402


def main():
    run, name = sys.argv[1], sys.argv[2]
    local = os.environ["SEED_LOCAL"]
    ckpt = os.path.join(RUNS, run, "jepa-latest.pth.tar")
    if not os.path.isfile(ckpt):
        sys.exit(f"no checkpoint {ckpt}")
    lc = os.path.join(local, "cache")
    os.makedirs(lc, exist_ok=True)
    t0 = time.time()
    for k in ("rgb.npy", "depth.npy", "normal.npy", "index.json"):
        src, dst = os.path.join(lp.CACHE, k), os.path.join(lc, k)
        if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
            shutil.copyfile(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
    print(f"image arrays copied to {lc} in {time.time() - t0:.0f} s", flush=True)
    lp.CACHE = lc
    lp.MODELS[name] = ("ijepa", ckpt, 8, "small", 128)  # load_encoder joins ROOT with an absolute path: the path itself
    print(f"{name}: {ckpt}; torch {torch.__version__}, {torch.cuda.get_device_name(0)}", flush=True)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(lp.MAX_GPU_GB * 2 ** 30 / total)
    arrs, tr, te, rooms = lp.load_data(False)
    if (len(tr), len(te), len(rooms)) != (26673, 2448, 16):
        sys.exit("the split differs from the local one (26,673 / 2,448 / 16 rooms)")
    lp.CACHE = local  # load_features writes feat_<name>.npy into CACHE
    lp.load_features(name, arrs["rgb"], False)
    torch.cuda.set_per_process_memory_fraction(1.0)


if __name__ == "__main__":
    main()
