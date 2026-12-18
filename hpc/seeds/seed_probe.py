"""The original linear probe (probes/linear_probe.py, unchanged: last-layer patch tokens of the target encoder, BatchNorm +
1x1 conv heads, 10 epochs, torch seed 0) on one finished seed run. Runs at the end of each wm_seed_train.sbatch job.
Steps are those of linear_probe.main(); only the paths differ.

Usage: seed_probe.py <run> <probe name>
  checkpoint  $SEED_RUNS/<run>/jepa-latest.pth.tar (default /scratch/jjp9216/wm/runs)
  result      $SEED_OUT/<probe name>.json + _heads.pt (default /scratch/jjp9216/wm/seeds/probe_results)
  probe code  $SEED_PROBES/linear_probe.py (default /scratch/jjp9216/wm/lin4/probes: the same code as the local
              probes/linear_probe.py from load_data on, and the same constants; the HPC lin4 check reproduced a local
              result exactly)
  image arrays are copied from the probe's cache to $SEED_LOCAL/cache (node-local /dev/shm), and the features are
  written there too; without SEED_LOCAL the cache is used where it is and the features go to a temp folder.
"""
import json
import os
import shutil
import sys
import tempfile
import time

PROBES = os.environ.get("SEED_PROBES", "/scratch/jjp9216/wm/lin4/probes")
RUNS = os.environ.get("SEED_RUNS", "/scratch/jjp9216/wm/runs")
OUT = os.environ.get("SEED_OUT", "/scratch/jjp9216/wm/seeds/probe_results")
os.environ.setdefault("LOCALAPPDATA", tempfile.gettempdir())
sys.path.insert(0, PROBES)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import linear_probe as lp  # noqa: E402


def main():
    run, name = sys.argv[1], sys.argv[2]
    ckpt = os.path.join(RUNS, run, "jepa-latest.pth.tar")
    if not os.path.isfile(ckpt):
        sys.exit(f"no checkpoint {ckpt}")
    os.makedirs(OUT, exist_ok=True)
    local = os.environ.get("SEED_LOCAL")
    if local:
        lc = os.path.join(local, "cache")
        os.makedirs(lc, exist_ok=True)
        t0 = time.time()
        for k in ("rgb.npy", "depth.npy", "normal.npy", "index.json"):
            src, dst = os.path.join(lp.CACHE, k), os.path.join(lc, k)
            if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                shutil.copyfile(src, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
        print(f"image arrays copied to {lc} in {time.time() - t0:.0f} s", flush=True)
        src_cache, lp.CACHE = lp.CACHE, lc
    else:
        src_cache = lp.CACHE
    feat_dir = local or tempfile.mkdtemp(prefix="seed_probe_")
    lp.MODELS[name] = ("ijepa", ckpt, 8, "small", 128)  # load_encoder joins ROOT with an absolute path: the path itself
    lp.OUT = OUT

    print(f"{name}: {ckpt}; torch {torch.__version__}, {torch.cuda.get_device_name(0)}", flush=True)
    free, total = torch.cuda.mem_get_info()  # as linear_probe.main()
    if free < (lp.MAX_GPU_GB + lp.HEADROOM_GB) * 2 ** 30:
        sys.exit(f"only {free / 2 ** 30:.1f} GB of GPU memory free; need {lp.MAX_GPU_GB + lp.HEADROOM_GB} GB")
    torch.cuda.set_per_process_memory_fraction(lp.MAX_GPU_GB * 2 ** 30 / total)
    torch.manual_seed(0)
    arrs, tr, te, test_rooms = lp.load_data(False)
    if (len(tr), len(te), len(test_rooms)) != (26673, 2448, 16):
        sys.exit("the split differs from the local one (26,673 / 2,448 / 16 rooms)")
    print(f"{name}: {len(tr)} train / {len(te)} test images; {len(test_rooms)} test rooms", flush=True)
    t0 = time.time()
    lp.CACHE, cache = feat_dir, lp.CACHE  # load_features writes feat_<name>.npy into CACHE
    try:
        feats = lp.load_features(name, arrs["rgb"], False)
        dim = feats.shape[2]
        probes = nn.ModuleDict({"depth": lp.Probe(dim, 1), "normal": lp.Probe(dim, 3)}).cuda()
        lp.train(probes, arrs, feats, tr, 10)
        res = lp.evaluate(probes, arrs, feats, te)
    finally:
        lp.CACHE = cache
        p = os.path.join(feat_dir, f"feat_{name}.npy")
        feats = None
        if os.path.exists(p):
            os.remove(p)  # this run's own feature file (5.7 GB), written above; rebuilt by rerunning the probe
        if not local:
            shutil.rmtree(feat_dir, ignore_errors=True)
    print(json.dumps(res, indent=1))
    res = {"model": name, "checkpoint": ckpt, "epochs": 10, "train_images": len(tr), "test_images": len(te),
           "test_rooms": test_rooms, "features": "extracted", "minutes": round((time.time() - t0) / 60, 1),
           "image_cache": src_cache, **res}
    json.dump(res, open(os.path.join(OUT, f"{name}.json.tmp"), "w"), indent=1)
    torch.save(probes.state_dict(), os.path.join(OUT, f"{name}_heads.pt"))
    os.replace(os.path.join(OUT, f"{name}.json.tmp"), os.path.join(OUT, f"{name}.json"))
    print("wrote", os.path.join(OUT, f"{name}.json"), flush=True)


if __name__ == "__main__":
    main()
