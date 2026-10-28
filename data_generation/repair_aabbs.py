"""Repair objects.json boxes from the scene's own renders. An object's box is replaced by the box of its rendered pixels
(every image, depth back-projected at the image's pose, 0.5-99.5 percentile per axis, +2 cm) when
  - its base position lies > 0.3 m outside its box (collision mesh away from the visible model), or
  - it has >= 200 rendered pixels and < 90% of them fall inside its box (+2 cm) (e.g. a bulletin board whose collision
    mesh is 0.55 m off but whose base position is still inside it).
Walls / floors / ceilings are left alone. Usage: python repair_aabbs.py <scene_dir>..."""
import glob
import json
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]  # branch_lib.py sits next to this script or one level up
from branch_lib import STRUCTURE, quat_to_mat

for sdir in sys.argv[1:]:
    p = os.path.join(sdir, "objects.json")
    doc = json.load(open(p))
    by_id = {o["instance_id"]: o for o in doc["objects"] if "aabb" in o and o["category"] not in STRUCTURE}
    pts = {i: [] for i in by_id}
    for jp in glob.glob(os.path.join(sdir, "*", "*.json")):
        m = json.load(open(jp))
        b = jp[:-5]
        inst = cv2.imread(b + ".seg_instance.png", cv2.IMREAD_UNCHANGED)
        d = cv2.imread(b + ".depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        K, R, t = np.array(m["K"]), quat_to_mat(np.array(m["quat_xyzw"])), np.array(m["position_m"])
        ok = d > 0
        for i in np.unique(inst[ok]):
            i = int(i)
            if i not in by_id:
                continue
            v, u = np.nonzero((inst == i) & ok)
            dd = d[v, u]
            pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * dd, -(v + 0.5 - K[1, 2]) / K[1, 1] * dd, -dd], -1)
            pts[i].append((pc @ R.T + t).astype(np.float32))
    n_fix = 0
    for i, o in by_id.items():
        if o.get("aabb_source", "").startswith("observed"):
            continue
        lo, hi, pos = np.array(o["aabb"][0]), np.array(o["aabb"][1]), np.array(o["position"])
        P = np.concatenate(pts[i]) if pts[i] else np.zeros((0, 3), np.float32)
        frac = float(np.all((P >= lo - 0.02) & (P <= hi + 0.02), axis=1).mean()) if len(P) else None
        off = bool(np.any(pos[:2] < lo[:2] - 0.3) or np.any(pos[:2] > hi[:2] + 0.3))
        if not (off or (frac is not None and len(P) >= 200 and frac < 0.9)):
            continue
        if not len(P):
            o["aabb_source"] = "collision (unverified: object never rendered)"
            continue
        nlo, nhi = np.percentile(P, 0.5, axis=0) - 0.02, np.percentile(P, 99.5, axis=0) + 0.02
        o["aabb_collision"] = o["aabb"]
        o["aabb"] = [nlo.round(4).tolist(), nhi.round(4).tolist()]
        o["aabb_source"] = f"observed ({len(P)} rendered pixels; {frac:.2f} were inside the old box)"
        n_fix += 1
        print(os.path.basename(sdir), o["name"], f"in-box {frac:.2f}", "old", np.round([lo, hi], 2).tolist(), "-> observed",
              np.round(o["aabb"], 2).tolist())
    json.dump(doc, open(p, "w"), indent=1)
    print(os.path.basename(sdir), f"{n_fix} box(es) repaired")
