"""Shared branch-capture helpers for smoke_test_scene.py (SMOKE_BRANCH=1)
and generate_branch_test.py. Pure numpy/PIL — no omnigibson imports here."""
import json
import os
import numpy as np

YAW = np.deg2rad(15.0)
PITCH = np.deg2rad(10.0)
STEP = 0.25  # meters

ACTIONS = ["identity", "yaw_left", "yaw_right", "pitch_up", "pitch_down",
           "forward", "back", "left", "right"]

ALL_MODALITIES = [
    "rgb", "depth", "depth_linear", "normal",
    "seg_semantic", "seg_instance", "seg_instance_id",
    "flow", "bbox_2d_tight", "bbox_2d_loose", "bbox_3d",
    "pointcloud",
]

# Annotators that never crash on Windows/Isaac 5.1. Replicator's Python/warp postprocess nodes
# (semantic segmentation -> also seg_instance + bboxes; pointcloud) natively crash the process at
# some views; the native instance-id path does not. seg_semantic, seg_instance and bbox_2d_tight are
# derived exactly from seg_instance_id (derive_labels), pointcloud from depth + K + pose.
SAFE_MODALITIES = ["rgb", "depth", "depth_linear", "normal", "seg_instance_id"]
DERIVED_MODALITIES = ["seg_semantic", "seg_instance", "bbox_2d_tight"]
STRUCTURE = ("walls", "floors", "ceilings")


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def axisangle_quat(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([axis * np.sin(angle / 2), [np.cos(angle / 2)]])


def quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


# USD camera that looks along world +X with world +Z up (camera local -Z -> +X, local +Y -> +Z).
# NOTE: the identity quaternion is NOT a level camera in USD -- it looks straight down at the floor.
_LOOK_PLUS_X = np.array([0.5, -0.5, -0.5, 0.5])


def look_quat(yaw, pitch=0.0):
    """Level USD camera orientation: heading `yaw` (rad, CCW from world +X), tilted by `pitch`
    (rad, positive = up) about its own right axis."""
    q = quat_mul(axisangle_quat([0, 0, 1], yaw), _LOOK_PLUS_X)
    return quat_mul(q, axisangle_quat([1, 0, 0], pitch))


# Rs_int living room, ~3 m of open floor ahead (the old (3.5, -3.4) was outside the building).
ANCHOR_POS = np.array([0.5, -0.5, 1.4])
ANCHOR_ORN = look_quat(np.deg2rad(-90.0), np.deg2rad(-10.0))


def _horizontal(v):
    v = np.array([v[0], v[1], 0.0])
    return v / np.linalg.norm(v)


def move_pose(pos, orn, action):
    """New (pos, orn) after a direction-conditioned action, always relative to the given pose.
    Yaw turns about world Z, pitch tilts about the camera's right axis, and steps move in the
    horizontal plane (an agent stepping, not flying along the optical axis).
    USD camera convention: looks along local -Z, up is local +Y."""
    R = quat_to_mat(orn)
    forward = _horizontal(R @ np.array([0.0, 0.0, -1.0]))
    right = _horizontal(R @ np.array([1.0, 0.0, 0.0]))
    pos, orn = np.array(pos, dtype=float), np.array(orn, dtype=float)
    if action == "identity":
        pass
    elif action == "yaw_left":
        orn = quat_mul(axisangle_quat([0, 0, 1], YAW), orn)
    elif action == "yaw_right":
        orn = quat_mul(axisangle_quat([0, 0, 1], -YAW), orn)
    elif action == "pitch_up":
        orn = quat_mul(orn, axisangle_quat([1, 0, 0], PITCH))
    elif action == "pitch_down":
        orn = quat_mul(orn, axisangle_quat([1, 0, 0], -PITCH))
    elif action == "forward":
        pos = pos + forward * STEP
    elif action == "back":
        pos = pos - forward * STEP
    elif action == "left":
        pos = pos - right * STEP
    elif action == "right":
        pos = pos + right * STEP
    else:
        raise ValueError(action)
    return pos, orn


def quat_slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    d = np.dot(q0, q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


def interp_poses(pos0, orn0, pos1, orn1, max_step_m=0.05, max_step_rad=np.deg2rad(3.0)):
    """Intermediate poses from (pos0, orn0) to (pos1, orn1), ending exactly at the target."""
    dist = np.linalg.norm(np.asarray(pos1) - np.asarray(pos0))
    ang = 2 * np.arccos(min(1.0, abs(float(np.dot(orn0, orn1)))))
    n = max(1, int(np.ceil(dist / max_step_m)), int(np.ceil(ang / max_step_rad)))
    return [(np.asarray(pos0) + (np.asarray(pos1) - np.asarray(pos0)) * t, quat_slerp(orn0, orn1, t))
            for t in np.linspace(1.0 / n, 1.0, n)]


def relative_pose(pos_a, orn_a, pos_b, orn_b):
    """SE(3) delta of pose b in pose a's camera frame: (translation, quaternion)."""
    dp = quat_to_mat(orn_a).T @ (np.asarray(pos_b) - np.asarray(pos_a))
    return dp, quat_mul(quat_conj(orn_a), orn_b)


# ---- anchor sampling from the scene's floor traversability map ----

MAP_RES = 0.01  # floor_trav_*.png: 1 px = 1 cm, world origin at the image centre


def load_trav_map(scene_dir, floor=0):
    """(free mask, clearance in metres to the nearest wall/furniture, room id map) for one floor.
    Room id 0 = not inside any room (the trav map also marks e.g. outdoor strips as free)."""
    import cv2
    trav = cv2.imread(os.path.join(scene_dir, "layout", f"floor_trav_{floor}.png"), cv2.IMREAD_GRAYSCALE)
    rooms = cv2.imread(os.path.join(scene_dir, "layout", f"floor_semseg_{floor}.png"), cv2.IMREAD_GRAYSCALE)
    free = (trav == 255).astype(np.uint8)
    clearance = cv2.distanceTransform(free, cv2.DIST_L2, 5) * MAP_RES
    return free, clearance, rooms


def world_to_map(xy, n):
    # same convention as omnigibson.maps.BaseMap.world_to_map: (row, col) = flip(xy / res + n / 2)
    return int(xy[1] / MAP_RES + n / 2), int(xy[0] / MAP_RES + n / 2)


def map_to_world(row, col, n):
    return np.array([(col - n / 2) * MAP_RES, (row - n / 2) * MAP_RES])


def free_distance(free, xy, yaw, max_d=6.0, step=0.05):
    """Metres of open floor from xy along heading yaw before hitting an obstacle."""
    n = free.shape[0]
    d_dir = np.array([np.cos(yaw), np.sin(yaw)])
    for d in np.arange(step, max_d, step):
        r, c = world_to_map(xy + d * d_dir, n)
        if not (0 <= r < n and 0 <= c < n) or not free[r, c]:
            return d
    return max_d


def sample_anchors(scene_dir, n, rng, min_clearance=0.4, min_sep=1.0, min_view=1.2,
                   height=(1.1, 1.5), pitch_deg=(-15.0, -5.0), n_yaws=16):
    """Anchor camera poses inside the scene's rooms: at least `min_clearance` m from any obstacle,
    `min_sep` m apart, facing a heading with at least `min_view` m of open floor ahead."""
    free, clearance, rooms = load_trav_map(scene_dir)
    N = free.shape[0]
    rows, cols = np.where((clearance >= min_clearance) & (rooms > 0))
    room_of = rooms[rows, cols]
    room_ids = np.unique(room_of)  # pick a room first, so big open-plan rooms don't take every anchor
    yaws = 2 * np.pi * np.arange(n_yaws) / n_yaws
    anchors = []
    for t in range(200 * n):
        if len(anchors) == n:
            break
        in_room = np.flatnonzero(room_of == room_ids[t % len(room_ids)])
        i = in_room[rng.integers(len(in_room))]
        xy = map_to_world(rows[i], cols[i], N)
        if any(np.linalg.norm(xy - a["pos"][:2]) < min_sep for a in anchors):
            continue
        dists = np.array([free_distance(free, xy, y) for y in yaws])
        ok = np.where(dists >= max(min_view, 0.7 * dists.max()))[0]
        if len(ok) == 0:
            continue
        yaw = yaws[rng.choice(ok)]
        jittered = yaw + rng.uniform(-0.5, 0.5) * 2 * np.pi / n_yaws
        if free_distance(free, xy, jittered) >= min_view:
            yaw = jittered
        pitch = np.deg2rad(rng.uniform(*pitch_deg))
        pos = np.array([xy[0], xy[1], rng.uniform(*height)])
        anchors.append(dict(pos=pos, orn=look_quat(yaw, pitch), yaw=float(yaw), pitch=float(pitch),
                            room_id=int(rooms[rows[i], cols[i]]), clearance=float(clearance[rows[i], cols[i]]),
                            view_dist=float(free_distance(free, xy, yaw))))
    return anchors


# ---- frame/pose consistency ----

def intrinsics(focal_length, horizontal_aperture, width, height):
    fx = width * focal_length / horizontal_aperture
    return np.array([[fx, 0, width / 2.0], [0, fx, height / 2.0], [0, 0, 1.0]])


def pose_check(depth_linear, pointcloud, pos, orn, K, rng, n_sample=400):
    """Median distance (m) between this frame's depth back-projected at the INTENDED pose and the
    frame's own world-frame pointcloud. ~0 when the frame was rendered at that pose; large when the
    renderer handed back a frame from an earlier pose. None if there is too little geometry."""
    d = np.asarray(depth_linear, dtype=np.float32)
    H, W = d.shape
    ok = np.isfinite(d) & (d > 0) & (d < 100)
    if ok.sum() < 50:
        return None
    v, u = np.nonzero(ok)
    idx = rng.choice(len(u), size=min(n_sample, len(u)), replace=False)
    u, v, dd = u[idx] + 0.5, v[idx] + 0.5, d[v[idx], u[idx]]
    p_cam = np.stack([(u - K[0, 2]) / K[0, 0] * dd, -(v - K[1, 2]) / K[1, 1] * dd, -dd], -1)
    p_world = (p_cam @ quat_to_mat(orn).T + np.asarray(pos)).astype(np.float32)
    pc = np.asarray(pointcloud, dtype=np.float32)[:, 3:6]
    pc = pc[np.any(pc != 0, axis=1)]
    if len(pc) < 50:
        return None
    d2 = (p_world ** 2).sum(1)[:, None] + (pc ** 2).sum(1)[None, :] - 2 * p_world @ pc.T
    return float(np.median(np.sqrt(np.clip(d2.min(1), 0, None))))


def obb_aabb(center, quat, extent):
    """World AABB (lo, hi) of an oriented box."""
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    corners = np.asarray(center) + (signs * np.asarray(extent) / 2) @ quat_to_mat(quat).T
    return corners.min(0), corners.max(0)


def match_object(path, objects):
    """Object record whose prim_path is the longest prefix of a mesh prim path (articulated
    objects' meshes live under e.g. /World/scene_0/articulated__bottom_cabinet_xxx_0/...)."""
    best = None
    for o in objects:
        p = o["prim_path"]
        if (path == p or path.startswith(p + "/")) and (best is None or len(p) > len(best["prim_path"])):
            best = o
    return best


def derive_labels(seg_id, seg_id_info, objects, background_id, unlabelled_id):
    """seg_semantic / seg_instance / bbox_2d_tight from seg_instance_id (mesh prim path per pixel).
    seg_semantic uses OmniGibson's global semantic class ids; seg_instance uses the per-scene object
    ids from objects.json (0 background, 1 unlabelled). bbox rows: [semantic_id, x0, y0, x1, y1, instance_id]."""
    seg_id = np.asarray(seg_id)
    sem = np.full(seg_id.shape, unlabelled_id, dtype=np.int64)
    inst = np.ones(seg_id.shape, dtype=np.int64)
    sem_info, inst_info = {}, {}
    for k, path in seg_id_info.items():
        m = seg_id == int(k)
        if not m.any():
            continue
        if path in ("background", "BACKGROUND"):
            sem[m], inst[m] = background_id, 0
            sem_info[str(background_id)], inst_info["0"] = "background", "background"
            continue
        o = match_object(path, objects)
        if o is None:
            sem_info[str(unlabelled_id)], inst_info["1"] = "unlabelled", "unlabelled"
            continue
        sem[m], inst[m] = o["semantic_id"], o["instance_id"]
        sem_info[str(o["semantic_id"])], inst_info[str(o["instance_id"])] = o["category"], o["name"]
    boxes = []
    by_inst = {o["instance_id"]: o for o in objects}
    for iid in np.unique(inst):
        if iid < 2:
            continue
        ys, xs = np.nonzero(inst == iid)
        boxes.append([int(by_inst[iid]["semantic_id"]), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), int(iid)])
    box_info = {str(b[0]): by_inst[b[5]]["category"] for b in boxes}
    return (sem, sem_info), (inst, inst_info), (boxes, box_info)


def aabb_check(depth_linear, seg_instance, objects, pos, orn, K, rng, n_sample=400, margin=0.10):
    """Fraction of sampled object pixels (walls/floors/ceilings excluded) whose depth, back-projected
    at the INTENDED pose, lands inside that object's world AABB (+margin). ~1 when the frame was
    rendered at that pose; drops when the renderer returned a frame from another pose.
    Pointcloud-free replacement for pose_check. None if too few object pixels."""
    d = np.asarray(depth_linear, dtype=np.float32)
    inst = np.asarray(seg_instance)
    by_inst = {o["instance_id"]: o for o in objects if o["category"] not in STRUCTURE and o.get("aabb")}
    ok = np.isfinite(d) & (d > 0) & np.isin(inst, list(by_inst))
    if ok.sum() < 30:
        return None
    v, u = np.nonzero(ok)
    idx = rng.choice(len(u), size=min(n_sample, len(u)), replace=False)
    u, v = u[idx], v[idx]
    dd = d[v, u]
    p_cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * dd, -(v + 0.5 - K[1, 2]) / K[1, 1] * dd, -dd], -1)
    p = p_cam @ quat_to_mat(orn).T + np.asarray(pos)
    lo = np.array([by_inst[i]["aabb"][0] for i in inst[v, u]]) - margin
    hi = np.array([by_inst[i]["aabb"][1] for i in inst[v, u]]) + margin
    return float(np.all((p >= lo) & (p <= hi), axis=1).mean())


def _save_png(arr, path):
    from PIL import Image
    Image.fromarray(arr).save(path)


def _colorize_ids(img):
    ids = np.unique(img)
    rng = np.random.default_rng(0)
    out_img = np.zeros((*img.shape, 3), dtype=np.uint8)
    for i in ids:
        out_img[img == i] = rng.integers(0, 255, 3)
    return out_img


def save_capture(obs, info, action, pos, orn, dt_ms, out_dir, modalities=None, extra=None):
    modalities = modalities or ALL_MODALITIES
    _probe = os.environ.get("BRANCH_NO_SAVE", "0")
    if _probe == "2":
        # probe: do not even touch obs (no np.asarray / stats) -- pure pose+get_obs+discard
        return {"action": action, "pos": np.asarray(pos).tolist(), "get_obs_ms": round(dt_ms, 1)}
    no_save = _probe == "1"  # stats only, no disk I/O
    bdir = os.path.join(out_dir, action)
    os.makedirs(bdir, exist_ok=True)
    report = {"action": action, "pos": np.asarray(pos).tolist(),
              "orn": [float(x) for x in np.asarray(orn)],
              "get_obs_ms": round(dt_ms, 1)}
    report.update(extra or {})
    for m in modalities:
        if m not in obs:
            report[m] = "MISSING"
            continue
        v = obs[m]
        try:
            if m == "rgb":
                arr = np.asarray(v)[..., :3].astype(np.uint8)
                if not no_save:
                    _save_png(arr, os.path.join(bdir, "rgb.png"))
                report[m] = f"png {arr.shape}"
            elif m in ("seg_semantic", "seg_instance", "seg_instance_id"):
                arr = np.asarray(v)
                n_ids = len(np.unique(arr))
                if not no_save:
                    np.save(os.path.join(bdir, f"{m}.npy"), arr)
                    _save_png(_colorize_ids(arr.astype(np.int64)), os.path.join(bdir, f"{m}.png"))
                report[m] = f"{arr.shape} ids={n_ids}"
            elif m in ("depth", "depth_linear"):
                arr = np.asarray(v, dtype=np.float32)
                if not no_save:
                    np.save(os.path.join(bdir, f"{m}.npy"), arr)
                finite = np.isfinite(arr)
                if not finite.any():
                    # all-inf is what an empty view (sky / outside the building) legitimately returns
                    report[m] = f"{arr.shape} NO_FINITE (view sees no geometry)"
                    continue
                report[m] = f"{arr.shape} min={arr[finite].min():.3f} max={arr[finite].max():.3f} finite={finite.mean():.2f}"
            elif m == "normal":
                arr = np.asarray(v, dtype=np.float32)
                if not no_save:
                    np.save(os.path.join(bdir, "normal.npy"), arr)
                report[m] = f"{arr.shape} mean={arr.mean():.3f}"
            elif m == "flow":
                arr = np.asarray(v, dtype=np.float32)
                if not no_save:
                    np.save(os.path.join(bdir, "flow.npy"), arr)
                mag = np.linalg.norm(arr[..., :2], axis=-1).mean()
                report[m] = f"{arr.shape} mean|flow|={mag:.3f}px"
            elif m == "pointcloud":
                arr = np.asarray(v, dtype=np.float32)
                if not no_save:
                    np.save(os.path.join(bdir, "pointcloud.npy"), arr)
                n_pts = int(np.any(arr[:, 3:6] != 0, axis=1).sum())  # rest is zero padding
                report[m] = f"{arr.shape} points={n_pts}"
            elif m.startswith("bbox"):
                boxes = v if isinstance(v, list) else []
                if not no_save:
                    with open(os.path.join(bdir, f"{m}.json"), "w") as fh:
                        json.dump([b if isinstance(b, (list, tuple)) else str(b) for b in boxes], fh, default=str)
                report[m] = f"{len(boxes)} boxes"
        except Exception as e:
            # Windows regime: any exception escaping to the Kit-embedded
            # interpreter teardown ends in a native access violation. Never let
            # one modality's degenerate buffer kill the capture.
            report[m] = f"DROPPED: {type(e).__name__}: {e}"
    if not no_save:
        for m in modalities:
            if m in info:
                try:
                    with open(os.path.join(bdir, f"{m}_info.json"), "w") as fh:
                        json.dump(info[m], fh, default=str)
                except Exception:
                    pass
        with open(os.path.join(bdir, "meta.json"), "w") as fh:
            json.dump(report, fh, indent=2, default=str)
    return report
