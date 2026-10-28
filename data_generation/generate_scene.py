"""Render one scene of the dataset (rules in dataset_lib.py). Run by run_dataset.py, one process per scene.

Writes <DS_OUT>/<scene>/:
  <room>/<stem>.{rgb,depth,normal,seg_semantic,seg_instance,seg_instance_id}.png + <stem>.json
  <room>/_sheet.png  contact sheet of every image of the room (make_sheet.py), written when the room is done
  index.jsonl        one row per image: room, anchor stem, move, draw, magnitude, exact delta from the anchor
  objects.json       per-scene object table (instance ids, categories, 3D boxes)
  plan.json          rooms and their capacity; rejects.jsonl  anchor candidates rejected at render time
  rooms_done.txt, progress.txt (BEGIN/END per candidate, for crash recovery), timing.jsonl, generate.log
and <DS_OUT>/classes.json (seg_semantic class index -> name), <DS_OUT>/events.log (ROOM_DONE / SCENE_DONE).

Rendering: reference path tracing (render_settings.json), crash-free annotators only (labels derived from
seg_instance_id), og.sim.render() until the rgb settles after every teleport, frames verified against their pose.
Env: DS_SCENE, DS_OUT (dataset), DS_ANCHORS (anchors per room, 10), DS_RES (128), DS_SPP (64), DS_SETTLE (8),
DS_MAX_RENDERS (32), DS_RGB_TOL (1.0), DS_SKIP_FILE (json list of candidate keys to skip). Resumable."""
import json
import os
import time
import numpy as np

T_START = time.time()
SCENE = os.environ["DS_SCENE"]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, os.environ.get("DS_OUT", "dataset"))
SCENE_OUT = os.path.join(OUT, SCENE)
os.makedirs(SCENE_OUT, exist_ok=True)
N_ANCHORS = int(os.environ.get("DS_ANCHORS", "10"))
RES = int(os.environ.get("DS_RES", "128"))
SETTLE = int(os.environ.get("DS_SETTLE", "8"))
MAX_RENDERS = int(os.environ.get("DS_MAX_RENDERS", "32"))
RGB_TOL = float(os.environ.get("DS_RGB_TOL", "1.0"))
REPEATS = int(os.environ.get("DS_REPEATS", "1"))  # identical frames required after a view arrives (2 cost ~15% more
                                                  # renders; the new view arrives in one step, stale frames are caught
                                                  # by the pose check)
START_RECHECK = os.environ.get("DS_START_RECHECK", "1") == "1"
SPP = int(os.environ.get("DS_SPP", "64"))  # 32 spp left denoiser blotches in dark rooms (up to 6.6% brightness
                                           # change between poses 1-3 cm apart; 1.8% at 64), at ~2x the cost per view
SKIP = set(json.load(open(os.environ["DS_SKIP_FILE"]))) if os.path.exists(os.environ.get("DS_SKIP_FILE", "")) else set()

_log = open(os.path.join(SCENE_OUT, "generate.log"), "a", encoding="utf-8")
_progress = open(os.path.join(SCENE_OUT, "progress.txt"), "a", encoding="utf-8")


def out(m):
    print(m, flush=True); _log.write(m + "\n"); _log.flush()


def progress(m):
    _progress.write(m + "\n"); _progress.flush(); os.fsync(_progress.fileno())


def event(m):
    with open(os.path.join(OUT, "events.log"), "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {m}\n")


def jsonl(name, row):
    with open(os.path.join(SCENE_OUT, name), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def read_jsonl(name):
    p = os.path.join(SCENE_OUT, name)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


out(f"=== generate_scene {SCENE} {time.strftime('%Y-%m-%d %H:%M:%S')} anchors/room={N_ANCHORS} ===")
from dataset_lib import (ROOM_MIN_ANCHORS, check_failure, delta, frame_checks, plan_scene, pose_m, save_frame,
                         stem, structure_ids, FRAME_FILES)

scene_dir = os.path.join(os.environ["OMNIGIBSON_DATA_PATH"], "behavior-1k-assets", "scenes", SCENE)
plan = plan_scene(scene_dir, SCENE)
rooms = [r for r in plan if r["capacity"] >= ROOM_MIN_ANCHORS]
json.dump({"scene": SCENE, "room_min_anchors": ROOM_MIN_ANCHORS, "anchors_per_room": N_ANCHORS,
           "rooms": [{k: r[k] for k in ("room", "instance_id", "capacity")} for r in plan]},
          open(os.path.join(SCENE_OUT, "plan.json"), "w"), indent=1)

# resume state: anchors already written, candidates already rejected, rooms finished
index = read_jsonl("index.jsonl")
have = {}
for row in index:
    if row["move"] == "start":
        have.setdefault(row["room"], set()).add(row["anchor"])
rejected = {r["key"] for r in read_jsonl("rejects.jsonl")}
rooms_done_p = os.path.join(SCENE_OUT, "rooms_done.txt")
rooms_done = set(open(rooms_done_p).read().split()) if os.path.exists(rooms_done_p) else set()
todo = [r for r in rooms if r["room"] not in rooms_done]
out(f"{len(rooms)}/{len(plan)} rooms hold {ROOM_MIN_ANCHORS} anchors; to do: {[r['room'] for r in todo]}")

# files of an anchor that was in flight when an earlier run died (not in the index) are removed
indexed = {row["stem"] for row in index}
for r in rooms:
    d = os.path.join(SCENE_OUT, r["room"])
    if os.path.isdir(d):
        for fn in os.listdir(d):
            if not fn.startswith("_") and fn.split(".")[0] not in indexed:
                os.remove(os.path.join(d, fn))

if not todo:
    out("nothing to do")
    progress("DONE")
    event(f"SCENE_DONE {SCENE} (already complete)")
    raise SystemExit(0)

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.utils.constants import semantic_class_name_to_id
from branch_lib import SAFE_MODALITIES, aabb_check, derive_labels, intrinsics, obb_aabb

# Rendering only (physics is never stepped): no collision setup, ~15% faster scene import; images are unchanged
# (OmniGibson's own data-playback renderer uses the same mode).
gm.VISUAL_ONLY = True
cfg = {"render": {"viewer_width": RES, "viewer_height": RES},
       "scene": {"type": "InteractiveTraversableScene", "scene_model": SCENE}, "robots": []}
env = og.Environment(cfg)
out(f"env created at {time.time() - T_START:.0f}s")
cam = og.sim.viewer_camera
for m in SAFE_MODALITIES:
    if m not in cam.modalities:
        cam.add_modality(m)
K = intrinsics(cam.focal_length, cam.horizontal_aperture, RES, RES)

# Reference path tracing with DS_SPP samples per pixel per frame and no world-space caches: every frame after a
# camera move is a complete image that does not depend on earlier views. OmniGibson's default real-time renderer
# builds indirect light up over ~50 frames after a teleport (start views came out up to 30% darker than their own
# moves in a large hall) and draws ceiling lights as black disks.
import carb.settings
RENDER_SETTINGS = {"/rtx/rendermode": "PathTracing", "/rtx/pathtracing/spp": SPP, "/rtx/pathtracing/totalSpp": SPP,
                   "/rtx/pathtracing/clampSpp": max(SPP, 64),  # per-frame spp cap (default 64)
                   "/rtx/pathtracing/optixDenoiser/enabled": True, "/rtx/pathtracing/lightcache/cached/enabled": False,
                   "/rtx/pathtracing/cached/enabled": False,
                   # Kit's default firefly clamp, set explicitly: off made dark rooms far noisier; clamping harder
                   # (down to 0.03x) did not help them and darkened bright halls up to 7x
                   "/rtx/pathtracing/fireflyFilter/enabled": True,
                   "/rtx/pathtracing/fireflyFilter/maxUnexposedIntensityPerSample": 3200.0,
                   "/rtx/pathtracing/fireflyFilter/maxUnexposedIntensityPerSampleDiffuse": 3200.0,
                   "/rtx/pathtracing/fireflyFilter/maxPerEmissiveUnexposedIntensity": 3200.0}
_carb = carb.settings.get_settings()
for k, v in RENDER_SETTINGS.items():
    (_carb.set_bool if isinstance(v, bool) else _carb.set_int if isinstance(v, int)
     else _carb.set_float if isinstance(v, float) else _carb.set_string)(k, v)
for _ in range(10):
    og.sim.render()
json.dump({k: _carb.get(k) for k in RENDER_SETTINGS}, open(os.path.join(SCENE_OUT, "render_settings.json"), "w"), indent=1)

# classes: OmniGibson's semantic ids are 31-bit name hashes -> store a uint16 index into a sorted name list
SEM_ID = semantic_class_name_to_id()
CLASS_NAMES = sorted(SEM_ID)
CLASS_INDEX = {SEM_ID[n]: i for i, n in enumerate(CLASS_NAMES)}
if not os.path.exists(os.path.join(OUT, "classes.json")):
    json.dump({"note": "seg_semantic.png value -> class name (index into this list); omnigibson_id = OmniGibson's id",
               "classes": [{"index": i, "name": n, "omnigibson_id": SEM_ID[n]} for i, n in enumerate(CLASS_NAMES)]},
              open(os.path.join(OUT, "classes.json"), "w"), indent=0)

OBJECTS = []
for i, o in enumerate(sorted(env.scene.objects, key=lambda o: o.name)):
    rec = {"instance_id": i + 2, "name": o.name, "category": o.category, "prim_path": o.prim_path,
           "semantic_id": int(SEM_ID.get(o.category, SEM_ID["object"]))}
    try:
        # o.aabb: ~0.01 s/object vs ~0.27 s for get_base_aligned_bbox (median 3 mm, p90 3.5 cm apart on Wainscott_0_int)
        lo, hi = (np.asarray(x, dtype=float) for x in o.aabb)
        p, q = (np.asarray(x, dtype=float) for x in o.get_position_orientation())
        src = "collision"
        if np.any(p[:2] < lo[:2] - 0.3) or np.any(p[:2] > hi[:2] + 0.3):
            # o.aabb is the collision mesh's box; some assets' collision mesh sits away from the visible model
            # (bookcase_vgzdul: 0.5-1.6 m) -> use the visual meshes for those
            c, qv, e, _ = o.get_base_aligned_bbox(visual=True)
            lo, hi = obb_aabb(*(np.asarray(x, dtype=float) for x in (c, qv, e)))
            src = "visual"
        rec.update(aabb=[lo.tolist(), hi.tolist()], aabb_source=src, position=p.tolist(), quat_xyzw=q.tolist())
    except Exception as ex:
        rec["bbox_error"] = f"{type(ex).__name__}: {ex}"
    OBJECTS.append(rec)
json.dump({"scene": SCENE, "note": "seg_instance.png value = instance_id (0 background, 1 unlabelled); aabb = world "
           "axis-aligned box [min, max] in m; position / quat_xyzw = object base pose", "objects": OBJECTS},
          open(os.path.join(SCENE_OUT, "objects.json"), "w"), indent=1)
STRUCT = structure_ids(OBJECTS)
T_LOADED = time.time()
out(f"scene loaded in {T_LOADED - T_START:.0f}s: {len(OBJECTS)} objects")
jsonl("timing.jsonl", {"event": "load", "seconds": round(T_LOADED - T_START, 1), "objects": len(OBJECTS)})
rng = np.random.default_rng(0)


def rgb_now():
    try:
        return np.asarray(cam._annotators["rgb"].get_data(), dtype=np.float32)[..., :3]
    except Exception:
        return None


def converge():
    """og.sim.render() until the new view has arrived and is final. With path tracing the frame for a new camera
    pose comes back ~3 renders late, already complete, and then repeats unchanged: render until the rgb has changed
    since the teleport and then repeated REPEATS times. A view that never visibly changes (same image as the previous
    view) is accepted after SETTLE renders. Returns (renders, mean |rgb change| when the new view arrived)."""
    prev, d_change, repeats = rgb_now(), None, 0
    for i in range(MAX_RENDERS):
        og.sim.render()
        cur = rgb_now()
        if cur is None or prev is None or cur.shape != prev.shape:
            prev = cur
            continue
        d = float(np.abs(cur - prev).mean())
        if d_change is None:
            if d > 0.3:
                d_change = d
            elif i + 1 >= SETTLE:
                return i + 1, None
        elif d < RGB_TOL:
            repeats += 1
            if repeats >= REPEATS:
                return i + 1, d_change
        else:
            repeats = 0
        prev = cur
    return MAX_RENDERS, d_change


def read(pos, orn):
    """Copied frame arrays + derived labels + pose check; never lets an exception escape into Kit."""
    try:
        obs, info = cam.get_obs()
        f = {k: np.array(obs[k]) for k in ("rgb", "depth_linear", "normal", "seg_instance_id")}
        (sem, sem_info), (inst, inst_info), (boxes, _) = derive_labels(
            f["seg_instance_id"], info["seg_instance_id"], OBJECTS, SEM_ID["background"], SEM_ID["unlabelled"])
        u, inv = np.unique(sem, return_inverse=True)
        f["seg_semantic"] = np.array([CLASS_INDEX[int(x)] for x in u], dtype=np.int64)[inv].reshape(sem.shape)
        f["seg_instance"] = inst
        f["labels"] = {"seg_semantic": {str(CLASS_INDEX[int(k)]): v for k, v in sem_info.items()},
                       "seg_instance": inst_info,
                       "seg_instance_id": {str(k): v for k, v in info["seg_instance_id"].items()},
                       "bbox_2d_tight": [[CLASS_INDEX[b[0]]] + b[1:] for b in boxes]}
        f["aabb_frac"] = aabb_check(f["depth_linear"], inst, OBJECTS, pos, orn, K, rng)
        return f, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def render_view(pose):
    """Teleport, settle, read; stale frames are re-rendered. Returns (frame, checks) or (None, error)."""
    pos, orn = pose_m(pose)
    cam.set_position_orientation(position=pos, orientation=orn)
    n, d_last = converge()
    f, err = None, None
    for attempt in range(5):
        f, err = read(pos, orn)
        if f is not None and (f["aabb_frac"] is None or f["aabb_frac"] >= 0.8):
            break
        og.sim.render(); og.sim.render()
        n += 2
    if f is None:
        return None, {"error": err}
    c = frame_checks(f["rgb"], f["depth_linear"], f["seg_instance"], STRUCT)
    c.update(aabb_frac=None if f["aabb_frac"] is None else round(f["aabb_frac"], 3), renders=n,
             rgb_delta=None if d_last is None else round(d_last, 3),
             stale=f["aabb_frac"] is not None and f["aabb_frac"] < 0.8)
    return f, c


def render_anchor(cand, used):
    """All 17 views of one anchor candidate, or the reason it is rejected. Nothing is written here."""
    t0 = time.time()
    a = cand["pose"]
    s0 = stem(SCENE, a)
    if s0 in used:
        return None, "start pose already used", 0
    f, c = render_view(a)
    tries = 1
    why = "error: " + c["error"] if f is None else check_failure(c, start=True)
    if why:
        return None, f"start: {why}", tries
    views = [{"move": "start", "draw": 0, "magnitude": 0, "unit": None, "pose": a, "stem": s0, "frame": f, "checks": c}]
    mine = {s0}
    for br in cand["branches"]:
        last = "no alternative"
        for alt in br["alternatives"]:
            s = stem(SCENE, alt["pose"])
            if s in used or s in mine:
                last = "pose already used"
                continue
            f, c = render_view(alt["pose"])
            tries += 1
            last = "error: " + c["error"] if f is None else check_failure(c, start=False)
            if not last:
                views.append({"move": br["move"], "draw": br["draw"], "magnitude": alt["magnitude"], "unit": alt["unit"],
                              "pose": alt["pose"], "stem": s, "frame": f, "checks": c})
                mine.add(s)
                break
        else:
            return None, f"{br['move']}#{br['draw']}: {last}", tries
    # START once more, last (DS_START_RECHECK, on by default): the first frame at a new spot can be wrong although
    # it passes the pose check -- mostly the first anchor of a room (19 of 43 room-first STARTs differed on
    # re-render, up to 10 grey levels mean |diff|; 9 of 374 other STARTs). Keep the re-render when it differs.
    if not START_RECHECK:
        return views, round(time.time() - t0, 2), tries
    try:
        f2, c2 = render_view(a)
        tries += 1
        if f2 is not None:
            dd = round(float(np.abs(f2["rgb"][..., :3].astype(np.float32)
                                    - views[0]["frame"]["rgb"][..., :3].astype(np.float32)).mean()), 2)
            views[0]["checks"]["start_rerender_diff"] = dd
            if dd > 1.0 and check_failure(c2, start=True) is None:
                c2.update(start_rerender_diff=dd, start_replaced=True)
                views[0]["frame"], views[0]["checks"] = f2, c2
    except Exception as e:  # the re-check must never cost the anchor
        views[0]["checks"]["start_rerender_error"] = f"{type(e).__name__}: {e}"
    return views, round(time.time() - t0, 2), tries


def write_anchor(room, views):
    a = views[0]
    rdir = os.path.join(SCENE_OUT, room)
    for v in views:
        dp, dq = delta(a["pose"], v["pose"])
        pos, orn = pose_m(v["pose"])
        meta = {"stem": v["stem"], "scene": SCENE, "room": room, "anchor": a["stem"], "move": v["move"], "draw": v["draw"],
                "magnitude": v["magnitude"], "unit": v["unit"],
                "pose_cm_deg": {k: v["pose"][k] for k in ("x", "y", "z", "yaw", "pitch")},
                "position_m": [round(float(x), 4) for x in pos], "quat_xyzw": [round(float(x), 7) for x in orn],
                "delta_from_anchor": {"position_cam_m": dp, "quat_xyzw": dq},
                "K": K.tolist(), "resolution": [RES, RES], "labels": v["frame"]["labels"], "checks": v["checks"]}
        save_frame(rdir, v["stem"], v["frame"], meta)
    for v in views:  # index rows only after every file of the anchor is on disk
        dp, dq = delta(a["pose"], v["pose"])
        jsonl("index.jsonl", {"room": room, "anchor": a["stem"], "move": v["move"], "draw": v["draw"],
                              "magnitude": v["magnitude"], "unit": v["unit"], "stem": v["stem"],
                              "delta_position_cam_m": dp, "delta_quat_xyzw": dq})


used = set(indexed)
n_img_total = 0
for r in todo:
    room = r["room"]
    t_room, renders_room, tries_room, n_rej = time.time(), 0, 0, 0
    n_have = len(have.get(room, ()))
    # warm-up: the first frames at a new spot of the scene can be wrong (a room's first START differed on re-render
    # in 19 of 43 rooms; one came back black); render the room's first candidate pose and throw it away
    if r["candidates"] and n_have < N_ANCHORS:
        try:
            render_view(r["candidates"][0]["pose"])
            for _ in range(6):
                og.sim.render()
        except Exception as e:
            out(f"  warm-up failed: {type(e).__name__}: {e}")
    for cand in r["candidates"]:
        if n_have >= N_ANCHORS:
            break
        key = f"{room}/{cand['id']}"
        if key in SKIP or key in rejected or stem(SCENE, cand["pose"]) in have.get(room, ()):
            continue
        progress(f"BEGIN {key}")
        views, info, tries = render_anchor(cand, used)
        tries_room += tries
        if views is None:
            n_rej += 1
            jsonl("rejects.jsonl", {"key": key, "reason": info})
            out(f"  {key} rejected: {info}")
        else:
            write_anchor(room, views)
            used.update(v["stem"] for v in views)
            renders_room += sum(v["checks"]["renders"] for v in views)
            n_have += 1
            out(f"  {key} -> {views[0]['stem']} ({info}s, {tries} renders of views)")
        progress(f"END {key}")
    secs = time.time() - t_room
    n_img = n_have * 17 - len(have.get(room, ())) * 17
    n_img_total += n_img
    jsonl("timing.jsonl", {"event": "room", "room": room, "anchors": n_have, "new_images": n_img, "views_rendered": tries_room,
                           "rejected_candidates": n_rej, "seconds": round(secs, 1)})
    with open(rooms_done_p, "a") as fh:
        fh.write(room + "\n")
    try:
        from make_sheet import room_sheet
        room_sheet(SCENE_OUT, room)
    except Exception as e:
        out(f"  sheet failed: {type(e).__name__}: {e}")
    out(f"ROOM_DONE {room}: {n_have} anchors, {n_img} new images, {tries_room} views rendered, {n_rej} candidates rejected, {secs:.0f}s")
    event(f"ROOM_DONE {SCENE}/{room} anchors={n_have} images={n_have * 17} rejected={n_rej} seconds={secs:.0f}")

T_END = time.time()
jsonl("timing.jsonl", {"event": "scene", "load_s": round(T_LOADED - T_START, 1), "render_s": round(T_END - T_LOADED, 1),
                       "new_images": n_img_total})
out(f"SCENE_DONE {SCENE}: {n_img_total} new images; load {T_LOADED - T_START:.0f}s, render {T_END - T_LOADED:.0f}s")
event(f"SCENE_DONE {SCENE} new_images={n_img_total} load_s={T_LOADED - T_START:.0f} render_s={T_END - T_LOADED:.0f}")
progress("DONE")
og.shutdown()
