"""Contact sheet of one room of the dataset: every image of every anchor in one PNG, for validation.

Rows = anchors. Columns = start view, the 2 draws of each move (turn L/R, look up/down, step fwd/back/L/R),
then the start view's depth, normals (world frame) and semantic labels. Header: floor plan of the room
(white = free floor, blue tint = this room) with each anchor's spot, heading arrow and step targets, and a
summary of the frame checks. Tiles with a warning (no pose check possible, render limit hit) get an orange frame.
Usage: python make_sheet.py <dataset>/<scene> <room> [out.png]    (default out: <dataset>/<scene>/<room>/_sheet.png)"""
import json
import os
import re
import sys
import zlib
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset_lib import MOVES, DRAWS, room_maps
from branch_lib import MAP_RES

T = 128      # tile
GAP = 4
CAP = 15     # caption strip under each tile
LEFT = 118   # row label column
SHORT = {"turn_left": "turn L", "turn_right": "turn R", "look_up": "look up", "look_down": "look dn",
         "step_forward": "step fwd", "step_back": "step back", "step_left": "step L", "step_right": "step R"}
EXTRA = ["depth", "normal", "labels"]


def _font(size):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _label_color(name):
    h = zlib.crc32(name.encode())
    return np.array([(h >> 16) & 255, (h >> 8) & 255, h & 255], np.uint8) // 2 + 100


def _img(path, flag=cv2.IMREAD_UNCHANGED):
    a = cv2.imread(path, flag)
    if a is None:
        return None
    return a[..., ::-1] if a.ndim == 3 else a


def _depth_vis(p):
    d = _img(p)
    if d is None:
        return np.full((T, T, 3), 255, np.uint8)
    v = np.clip(d.astype(np.float32) / 1000 / 8.0, 0, 1)  # 0-8 m
    rgb = cv2.applyColorMap((255 - v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    rgb[d == 0] = 0
    return rgb


def _labels_vis(p, labels):
    s = _img(p)
    if s is None:
        return np.full((T, T, 3), 255, np.uint8)
    out = np.zeros((*s.shape, 3), np.uint8)
    for v in np.unique(s):
        name = labels.get(str(int(v)), "?")
        out[s == v] = (30, 30, 30) if name in ("background", "unlabelled") else _label_color(name)
    return out


def _floor_plan(scene_dir, room, anchors, height):
    free, _, ins, names = room_maps(scene_dir)
    rid = {v: k for k, v in names.items()}[room]
    n = free.shape[0]
    rows, cols = np.nonzero(ins == rid)
    pad = 60
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad, n)
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad, n)
    img = np.where(free[r0:r1, c0:c1, None], 235, 90).astype(np.uint8).repeat(3, 2)
    mask = ins[r0:r1, c0:c1] == rid
    img[mask] = (img[mask] * np.array([0.75, 0.85, 1.0])).astype(np.uint8)
    img = np.ascontiguousarray(img[::-1])  # map rows grow with world +y: flip so the plan is a top-down view (+y up)
    s = height / (r1 - r0)
    im = Image.fromarray(img).resize((max(1, int((c1 - c0) * s)), height), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    f = _font(13)

    def px(x_cm, y_cm):
        return ((x_cm / 100 / MAP_RES + n / 2 - c0) * s, (r1 - (y_cm / 100 / MAP_RES + n / 2)) * s)

    for i, (a, steps) in enumerate(anchors):
        x, y = px(a["x"], a["y"])
        for p in steps:
            sx, sy = px(p["x"], p["y"])
            dr.line([x, y, sx, sy], fill=(120, 120, 120), width=1)
            dr.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(90, 90, 90))
        th = np.deg2rad(a["yaw"])
        L = 0.5 / MAP_RES * s  # 50 cm arrow
        hx, hy = x + L * np.cos(th), y - L * np.sin(th)  # +y world = up on the plan
        dr.line([x, y, hx, hy], fill=(220, 30, 30), width=3)
        dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(220, 30, 30))
        dr.text((x + 5, y - 15), f"a{i}", fill=(160, 0, 0), font=f)
    return im


def room_sheet(scene_out, room, out_png=None):
    scene = os.path.basename(os.path.normpath(scene_out))
    rows = [json.loads(l) for l in open(os.path.join(scene_out, "index.jsonl"), encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["room"] == room]
    anchors = list(dict.fromkeys(r["anchor"] for r in rows))
    by = {(r["anchor"], r["move"], r["draw"]): r for r in rows}
    rdir = os.path.join(scene_out, room)
    cols = [("start", 0)] + [(m, d) for m in MOVES for d in range(DRAWS)]
    ncol = len(cols) + len(EXTRA)
    header_h = 300
    W = LEFT + ncol * (T + GAP)
    H = header_h + 26 + max(1, len(anchors)) * (T + CAP + GAP)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    f_small, f_mid, f_big = _font(12), _font(15), _font(22)

    metas, plan_anchors = {}, []
    for a in anchors:
        for (m, d) in cols:
            r = by.get((a, m, d))
            if r:
                metas[r["stem"]] = json.load(open(os.path.join(rdir, r["stem"] + ".json")))
        start = metas[by[(a, "start", 0)]["stem"]]["pose_cm_deg"]
        steps = [metas[by[(a, m, d)]["stem"]]["pose_cm_deg"] for m in MOVES if m.startswith("step") for d in range(DRAWS)
                 if (a, m, d) in by]
        plan_anchors.append((start, steps))

    scene_dir = os.path.join(os.environ["OMNIGIBSON_DATA_PATH"], "behavior-1k-assets", "scenes", scene)
    try:
        fp = _floor_plan(scene_dir, room, plan_anchors, header_h - 10)
        sheet.paste(fp, (5, 5))
        x_text = fp.width + 20
    except Exception as e:
        dr.text((5, 5), f"floor plan failed: {e}", fill=(200, 0, 0), font=f_mid)
        x_text = 400

    # summary of checks
    ch = [m["checks"] for m in metas.values()]
    aabb = [c["aabb_frac"] for c in ch if c.get("aabb_frac") is not None]
    rej = []
    p = os.path.join(scene_out, "rejects.jsonl")
    if os.path.exists(p):
        rej = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip() and json.loads(l)["key"].startswith(room + "/")]
    lines = [f"{scene} / {room}", f"{len(anchors)} anchors, {len(metas)} images ({len(rej)} candidates rejected)",
             f"pose check (object px in own 3D box): min {min(aabb) if aabb else 'n/a'}, "
             f"median {np.median(aabb) if aabb else 'n/a'}, not checkable {len(ch) - len(aabb)}",
             f"geometry fraction min {min(c['geom_frac'] for c in ch) if ch else 'n/a'}; "
             f"near (<0.3 m) max {max(c['near_frac'] for c in ch) if ch else 'n/a'}",
             f"renders per view: max {max(c['renders'] for c in ch) if ch else 'n/a'}; "
             f"objects in start views: min {min((metas[by[(a, 'start', 0)]['stem']]['checks']['n_objects'] for a in anchors), default='n/a')}"]
    reasons = {}
    for r in rej:
        k = re.sub(r"#\d|\d+(\.\d+)?", "", r["reason"]).replace("( )", "").strip(" ,")
        reasons[k] = reasons.get(k, 0) + 1
    if reasons:
        lines.append("rejected: " + "; ".join(f"{k} x{v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:5]))
    lines.append("row label: anchor, z cm, pitch, yaw.  tiles: move + magnitude (deg / cm).  orange frame = warning")
    for i, l in enumerate(lines):
        dr.text((x_text, 10 + i * 30), l, fill=(0, 0, 0), font=f_big if i == 0 else f_mid)

    # column headers
    y0 = header_h
    for j, (m, d) in enumerate(cols + [(e, 0) for e in EXTRA]):
        lab = "START" if m == "start" else SHORT.get(m, m)
        dr.text((LEFT + j * (T + GAP) + 4, y0 + 4), lab, fill=(0, 0, 0), font=f_mid)
    y0 += 26
    for i, a in enumerate(anchors):
        y = y0 + i * (T + CAP + GAP)
        st = metas[by[(a, "start", 0)]["stem"]]
        pc = st["pose_cm_deg"]
        dr.text((4, y + 10), f"a{i}", fill=(160, 0, 0), font=f_big)
        dr.text((4, y + 42), f"z {pc['z']}", fill=(0, 0, 0), font=f_mid)
        dr.text((4, y + 62), f"pitch {pc['pitch']}", fill=(0, 0, 0), font=f_mid)
        dr.text((4, y + 82), f"yaw {pc['yaw']}", fill=(0, 0, 0), font=f_mid)
        for j, (m, d) in enumerate(cols):
            r = by.get((a, m, d))
            x = LEFT + j * (T + GAP)
            if r is None:
                dr.rectangle([x, y, x + T, y + T], outline=(255, 0, 0), width=3)
                continue
            rgb = _img(os.path.join(rdir, r["stem"] + ".rgb.png"))
            if rgb is not None:
                sheet.paste(Image.fromarray(np.ascontiguousarray(rgb)), (x, y))
            c = metas[r["stem"]]["checks"]
            if c.get("aabb_frac") is None or c["renders"] >= 32:
                dr.rectangle([x, y, x + T - 1, y + T - 1], outline=(255, 140, 0), width=3)
            cap = "start" if m == "start" else f"{SHORT[m]} {r['magnitude']}{'°' if r['unit'] == 'deg' else 'cm'}"
            dr.text((x + 2, y + T + 1), cap, fill=(0, 0, 0), font=f_small)
        base = os.path.join(rdir, st["stem"])
        extras = [_depth_vis(base + ".depth.png"), _img(base + ".normal.png"),
                  _labels_vis(base + ".seg_semantic.png", st["labels"]["seg_semantic"])]
        for k, e in enumerate(extras):
            x = LEFT + (len(cols) + k) * (T + GAP)
            if e is not None:
                sheet.paste(Image.fromarray(np.ascontiguousarray(e)), (x, y))
            dr.text((x + 2, y + T + 1), EXTRA[k] + " (start)", fill=(0, 0, 0), font=f_small)
    out_png = out_png or os.path.join(rdir, "_sheet.png")
    sheet.save(out_png)
    return out_png


if __name__ == "__main__":
    print(room_sheet(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
