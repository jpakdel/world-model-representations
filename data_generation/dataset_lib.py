"""Dataset rules (pure numpy/cv2; no omnigibson imports): which camera poses to render in a scene, how to
name them, how to check a rendered frame, and how to store it compactly. Used by generate_scene.py.

Rooms: every room instance of the scene (layout/floor_insseg_0.png) that can hold ROOM_MIN_ANCHORS anchors.
Anchor = a start view: a spot in the room >= 40 cm from walls/furniture, facing >= 1.2 m of open floor, from
which the camera can step >= 25 cm forward/back/left/right; spots >= 1.0 m apart first, then >= 0.5 m, then up
to 3 headings >= 90 deg apart per spot. Camera 1.10-1.50 m high, tilted 5-15 deg down, never rolled.
Per anchor 17 images: the start view + 2 random draws of each of 8 moves, every move relative to the start:
  turn_left / turn_right              15-180 deg about the vertical axis
  look_up / look_down                 15-75 deg about the camera's right axis
  step_forward/back/left/right        25-100 cm horizontally, as far as the floor allows (the whole path
                                      stays >= 30 cm from walls/furniture)
Every pose is snapped to whole cm / whole degrees BEFORE rendering, so a file name is its exact pose:
  {scene}__x{+XXXX}_y{+YYYY}_z{ZZZ}_yaw{YYY}_p{+PP}
  x, y, z in cm in the scene's world frame; yaw in deg CCW from world +x (0-359); pitch in deg (- = down)."""
import json
import os
import re
import zlib
import cv2
import numpy as np

from branch_lib import MAP_RES, STRUCTURE, look_quat, map_to_world, relative_pose

ROOM_MIN_ANCHORS = 10      # rooms that cannot hold this many anchors are left out
N_CANDIDATES = 30          # anchor candidates planned per room (spares replace views rejected at render time)
ANCHOR_CLEARANCE = 0.40    # m, anchor spot to nearest wall/furniture (traversability map)
PATH_CLEARANCE = 0.30      # m, every point of a step's path to nearest wall/furniture
MIN_VIEW = 1.2             # m of open floor ahead of an anchor
SEPARATIONS = (1.0, 0.5)   # m between anchor spots in a room: first pass, second pass
MAX_HEADINGS = 3           # per spot, >= 90 deg apart
HEIGHT_CM = (110, 150)
PITCH_DEG = (-15, -5)
TURN_DEG = (15, 180)
LOOK_DEG = (15, 75)
STEP_CM = (25, 100)
MOVES = ["turn_left", "turn_right", "look_up", "look_down", "step_forward", "step_back", "step_left", "step_right"]
DRAWS = 2                  # random draws of each move per anchor
ALTERNATIVES = 4           # magnitudes tried per draw if the rendered view fails a check
STEP_DIR = {"step_forward": 0, "step_back": 180, "step_left": 90, "step_right": -90}  # deg from the heading

# rendered-frame checks
GEOM_MIN = 0.90            # fraction of pixels that hit geometry (rest: sky / void)
NEAR_MAX = 0.01            # fraction of pixels closer than NEAR_M
NEAR_M = 0.30
OBJ_MIN_PX = 20            # a non-structural object counts as visible with this many pixels
START_MIN_OBJECTS = 3      # visible objects required in a start view
START_MIN_EDGE = 0.12      # fraction of start-view pixels on a visible edge (|Sobel| > 40); rejects near-blank
                           # starts (a shower stall filling the view: 0.08-0.10; the 88 other test starts >= 0.146)
AABB_MIN = 0.80            # pose check: object pixels inside their object's 3D box (lower = stale frame)

STEM_RE = re.compile(r"^(?P<scene>.+)__x(?P<x>[+-]\d{4})_y(?P<y>[+-]\d{4})_z(?P<z>\d{3})_yaw(?P<yaw>\d{3})_p(?P<p>[+-]\d{2})$")
FRAME_FILES = ("rgb", "depth", "normal", "seg_semantic", "seg_instance", "seg_instance_id")


# ---- names and poses ----

def stem(scene, pose):
    return (f"{scene}__x{pose['x']:+05d}_y{pose['y']:+05d}_z{pose['z']:03d}"
            f"_yaw{pose['yaw'] % 360:03d}_p{pose['pitch']:+03d}")


def parse_stem(s):
    """{'scene', 'x', 'y', 'z' (cm), 'yaw', 'pitch' (deg)} from a file stem."""
    m = STEM_RE.match(s)
    return {"scene": m["scene"], "x": int(m["x"]), "y": int(m["y"]), "z": int(m["z"]), "yaw": int(m["yaw"]),
            "pitch": int(m["p"])}


def pose_m(pose):
    """(position m, quaternion xyzw) of a cm/deg pose dict."""
    pos = np.array([pose["x"], pose["y"], pose["z"]], dtype=float) / 100
    return pos, look_quat(np.deg2rad(pose["yaw"]), np.deg2rad(pose["pitch"]))


# ---- room maps and planning ----

def room_maps(scene_dir):
    """(free mask, clearance m, room instance map, {instance id: room name}). Room names follow OmniGibson's
    SegmentationMap: <room type>_<k>, k counting rooms of that type in ascending instance-id order."""
    lay = os.path.join(scene_dir, "layout")
    trav = cv2.imread(os.path.join(lay, "floor_trav_0.png"), cv2.IMREAD_GRAYSCALE)
    sem = cv2.imread(os.path.join(lay, "floor_semseg_0.png"), cv2.IMREAD_GRAYSCALE)
    ins = cv2.imread(os.path.join(lay, "floor_insseg_0.png"), cv2.IMREAD_GRAYSCALE)
    free = (trav == 255).astype(np.uint8)
    clearance = cv2.distanceTransform(free, cv2.DIST_L2, 5) * MAP_RES
    if ins.shape != free.shape:
        ins = cv2.resize(ins, free.shape[::-1], interpolation=cv2.INTER_NEAREST)
        sem = cv2.resize(sem, free.shape[::-1], interpolation=cv2.INTER_NEAREST)
    cats = [l.rstrip() for l in open(os.path.join(scene_dir, "..", "..", "metadata", "room_categories.txt"))]
    names, count = {}, {}
    for i in np.unique(ins):
        if i == 0:
            continue
        r, c = np.argwhere(ins == i)[0]
        t = cats[sem[r, c] - 1] if sem[r, c] > 0 else "room"
        names[int(i)] = f"{t}_{count.get(t, 0)}"
        count[t] = count.get(t, 0) + 1
    return free.astype(bool), clearance, ins, names


def clear_run(mask, xy, yaw_deg, max_d, step=0.02):
    """Metres from xy along heading yaw_deg for which mask stays True (capped at max_d)."""
    n = mask.shape[0]
    th = np.deg2rad(yaw_deg)
    ts = np.arange(step, max_d + 1e-9, step)
    p = np.asarray(xy)[None] + ts[:, None] * np.array([np.cos(th), np.sin(th)])
    r, c = (p[:, 1] / MAP_RES + n / 2).astype(int), (p[:, 0] / MAP_RES + n / 2).astype(int)
    inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    ok = np.zeros(len(ts), bool)
    ok[inside] = mask[r[inside], c[inside]]
    bad = np.flatnonzero(~ok)
    return max_d if len(bad) == 0 else float(ts[bad[0]] - step)


def _valid_yaws(free, path_ok, xy, rng):
    """Integer headings (16 around the circle, randomly offset) that face >= MIN_VIEW m of open floor and
    leave room in all four step directions for DRAWS x ALTERNATIVES distinct step lengths (>= 32 cm)."""
    min_step = (STEP_CM[0] + DRAWS * ALTERNATIVES - 1) / 100
    base = rng.uniform(0, 22.5)
    out = []
    for k in range(16):
        yaw = int(round(base + 22.5 * k)) % 360
        if clear_run(free, xy, yaw, MIN_VIEW) < MIN_VIEW - 1e-6:
            continue
        if all(clear_run(path_ok, xy, yaw + d, min_step) >= min_step - 1e-6 for d in STEP_DIR.values()):
            out.append(yaw)
    return out


def _ang_dist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _draw_branches(anchor, path_ok, rng):
    """For each move, DRAWS draws x ALTERNATIVES magnitudes (distinct where the range allows) -> poses.
    Draw k's first magnitude is used unless its rendered view fails a check."""
    xy = np.array([anchor["x"], anchor["y"]]) / 100
    branches = []
    for move in MOVES:
        if move.startswith("step"):
            yaw = anchor["yaw"] + STEP_DIR[move]
            lo = STEP_CM[0]
            hi = max(lo, min(STEP_CM[1], int(np.floor(clear_run(path_ok, xy, yaw, STEP_CM[1] / 100) * 100 + 1e-6))))
        else:
            lo, hi = TURN_DEG if move.startswith("turn") else LOOK_DEG
        vals = rng.permutation(np.arange(lo, hi + 1))[:DRAWS * ALTERNATIVES]
        vals = np.resize(vals, DRAWS * ALTERNATIVES)  # tiny ranges repeat
        for d in range(DRAWS):
            alts = []
            for m in vals[d::DRAWS]:
                m = int(m)
                p = dict(anchor)
                if move == "turn_left":
                    p["yaw"] = (anchor["yaw"] + m) % 360
                elif move == "turn_right":
                    p["yaw"] = (anchor["yaw"] - m) % 360
                elif move == "look_up":
                    p["pitch"] = anchor["pitch"] + m
                elif move == "look_down":
                    p["pitch"] = anchor["pitch"] - m
                else:
                    th = np.deg2rad(anchor["yaw"] + STEP_DIR[move])
                    p["x"] = int(round(anchor["x"] + m * np.cos(th)))
                    p["y"] = int(round(anchor["y"] + m * np.sin(th)))
                alts.append({"magnitude": m, "unit": "cm" if move.startswith("step") else "deg", "pose": p})
            branches.append({"move": move, "draw": d, "alternatives": alts})
    return branches


def plan_room(free, clearance, ins, room_id, rng, n_candidates=N_CANDIDATES):
    """Ordered anchor candidates (with their branch draws) for one room."""
    n = free.shape[0]
    path_ok = clearance >= PATH_CLEARANCE
    rows, cols = np.nonzero((ins == room_id) & (clearance >= ANCHOR_CLEARANCE))
    keep = (rows % 10 == 0) & (cols % 10 == 0)  # 10 cm grid of spots
    rows, cols = rows[keep], cols[keep]
    order = rng.permutation(len(rows))
    spots = []  # [xy, valid yaws, chosen yaws]
    cands = []

    def add(spot, yaw):
        xy = spot[0]
        a = {"x": int(round(xy[0] * 100)), "y": int(round(xy[1] * 100)),
             "z": int(rng.integers(HEIGHT_CM[0], HEIGHT_CM[1] + 1)), "yaw": int(yaw),
             "pitch": int(rng.integers(PITCH_DEG[0], PITCH_DEG[1] + 1))}
        spot[2].append(yaw)
        cands.append({"id": f"c{len(cands):02d}", "pose": a, "branches": _draw_branches(a, path_ok, rng)})

    checked = {}
    for sep in SEPARATIONS:
        for i in order:
            if len(cands) >= n_candidates:
                break
            xy = map_to_world(rows[i], cols[i], n)
            if any(np.hypot(*(xy - s[0])) < sep for s in spots):
                continue
            if i not in checked:
                checked[i] = _valid_yaws(free, path_ok, xy, rng)
            if not checked[i]:
                continue
            spot = [xy, checked[i], []]
            spots.append(spot)
            add(spot, rng.choice(checked[i]))
    for spot in spots:  # extra headings at spots already used
        for yaw in rng.permutation(spot[1]):
            if len(cands) >= n_candidates:
                break
            if len(spot[2]) < MAX_HEADINGS and all(_ang_dist(yaw, c) >= 90 for c in spot[2]):
                add(spot, yaw)
    return cands


def plan_scene(scene_dir, scene, n_candidates=N_CANDIDATES):
    """All rooms of a scene with their candidates (deterministic per scene name)."""
    rng = np.random.default_rng(zlib.crc32(scene.encode()))
    free, clearance, ins, names = room_maps(scene_dir)
    rooms = []
    for rid, name in sorted(names.items()):
        cands = plan_room(free, clearance, ins, rid, rng, n_candidates)
        rooms.append({"room": name, "instance_id": rid, "capacity": len(cands), "candidates": cands})
    return rooms


# ---- rendered-frame checks and storage ----

def frame_checks(rgb, depth_linear, seg_instance, structure_ids):
    d = np.asarray(depth_linear, dtype=np.float32)
    geo = np.isfinite(d) & (d > 0)
    inst = np.asarray(seg_instance)
    ids, counts = np.unique(inst, return_counts=True)
    n_obj = int(sum(c >= OBJ_MIN_PX for i, c in zip(ids, counts) if i >= 2 and int(i) not in structure_ids))
    g = cv2.cvtColor(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge = float((np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) > 40).mean())
    return {"geom_frac": round(float(geo.mean()), 4), "near_frac": round(float((geo & (d < NEAR_M)).mean()), 4),
            "n_objects": n_obj, "rgb_mean": round(float(np.asarray(rgb)[..., :3].mean()), 1), "edge_frac": round(edge, 3)}


def check_failure(c, start):
    """Why a rendered view is rejected (None = keep)."""
    if c.get("stale"):
        return f"stale frame (aabb {c.get('aabb_frac')})"
    if c["geom_frac"] < GEOM_MIN:
        return f"open view, geometry {c['geom_frac']:.2f}"
    if c["near_frac"] > NEAR_MAX:
        return f"too close, {c['near_frac']:.2f} of pixels < {NEAR_M} m"
    if c["rgb_mean"] < 3:
        return "black frame"
    if start and c["n_objects"] < START_MIN_OBJECTS:
        return f"{c['n_objects']} objects visible"
    if start and c["edge_frac"] < START_MIN_EDGE:
        return f"near-blank view, edge fraction {c['edge_frac']:.2f}"
    return None


def _png(path, arr):
    if not cv2.imwrite(path, arr, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise IOError(f"could not write {path}")


def save_frame(room_dir, s, frame, meta):
    """Write one image's files: {s}.rgb.png (uint8), .depth.png (uint16 mm, planar, 0 = no geometry),
    .normal.png (uint8 (n+1)*127.5, world frame, 0,0,0 = no geometry), .seg_semantic.png (uint16 class index,
    classes.json), .seg_instance.png (uint16 object id, objects.json), .seg_instance_id.png (uint16 mesh id,
    paths in the json), .json (pose, intrinsics, labels, boxes, checks)."""
    os.makedirs(room_dir, exist_ok=True)
    b = os.path.join(room_dir, s)
    _png(b + ".rgb.png", np.ascontiguousarray(frame["rgb"][..., :3][..., ::-1]))
    d = frame["depth_linear"]
    geo = np.isfinite(d) & (d > 0)
    _png(b + ".depth.png", np.where(geo, np.clip(np.round(np.nan_to_num(d, posinf=0) * 1000), 1, 65535), 0).astype(np.uint16))
    nrm = frame["normal"][..., :3]
    enc = np.clip(np.round((nrm + 1) * 127.5), 0, 255).astype(np.uint8)
    enc[~(np.linalg.norm(nrm, axis=-1) > 0.5)] = 0
    _png(b + ".normal.png", np.ascontiguousarray(enc[..., ::-1]))
    for k in ("seg_semantic", "seg_instance", "seg_instance_id"):
        a = np.asarray(frame[k])
        if a.max() > 65535 or a.min() < 0:
            raise ValueError(f"{k} ids out of uint16 range")
        _png(f"{b}.{k}.png", a.astype(np.uint16))
    with open(b + ".json", "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))


def delta(anchor_pose, pose):
    """Exact SE(3) change from the anchor's camera to this camera, in the anchor camera's frame
    (x right, y up, z backward; USD camera convention)."""
    pa, qa = pose_m(anchor_pose)
    pb, qb = pose_m(pose)
    dp, dq = relative_pose(pa, qa, pb, qb)
    return [round(float(v), 5) for v in dp], [round(float(v), 6) for v in dq]


def structure_ids(objects):
    return {o["instance_id"] for o in objects if o["category"] in STRUCTURE}
