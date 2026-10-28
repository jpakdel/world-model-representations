"""Final dataset totals + integrity: every index row has its 7 files, no unindexed files, stems unique per scene,
stems parse back to the pose in their json; quality-flag exclusions -> clean counts. Writes <dataset>/summary.json.
Usage: python dataset_stats.py [<dataset dir>]   (default: dataset)"""
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]  # dataset_lib.py sits next to this script or one level up
from dataset_lib import FRAME_FILES, parse_stem

DS = sys.argv[1] if len(sys.argv) > 1 else "dataset"
tab = json.load(open(os.path.join(DS, "scene_table.json")))
q = json.load(open(os.path.join(DS, "quality_flags.json")))
excl_rooms = set(q["rooms"])
excl_anchors = set(q["anchors"])
tot = collections.Counter()
per_scene, problems, anchor_hist = {}, [], collections.Counter()
for s in sorted(tab):
    sd = os.path.join(DS, s)
    rows = [json.loads(l) for l in open(os.path.join(sd, "index.jsonl")) if l.strip()]
    stems = [r["stem"] for r in rows]
    if len(stems) != len(set(stems)):
        problems.append(f"{s}: duplicate stems")
    anchors = collections.defaultdict(set)
    clean = 0
    for r in rows:
        anchors[r["room"]].add(r["anchor"])
        for k in FRAME_FILES:
            if not os.path.exists(os.path.join(sd, r["room"], f"{r['stem']}.{k}.png")):
                problems.append(f"{s}/{r['room']}/{r['stem']}.{k}.png missing")
        if parse_stem(r["stem"])["scene"] != s:
            problems.append(f"{r['stem']}: scene mismatch")
        if f"{s}/{r['room']}" not in excl_rooms and f"{s}/{r['room']}/{r['anchor']}" not in excl_anchors:
            clean += 1
    indexed = {r["stem"] for r in rows}
    for f in glob.glob(os.path.join(sd, "*", "*")):
        b = os.path.basename(f)
        if not b.startswith("_") and b.split(".")[0] not in indexed:
            problems.append(f"unindexed file {f}")
    size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(sd, "*", "*")) if not os.path.basename(f).startswith("_"))
    eligible = len(open(os.path.join(sd, "rooms_done.txt")).read().split())
    for room, a in anchors.items():
        anchor_hist[len(a)] += 1
    per_scene[s] = {"eligible_rooms": eligible, "rooms_with_anchors": len(anchors), "anchors": sum(len(a) for a in anchors.values()),
                    "images": len(rows), "clean_images": clean, "bytes": size}
    for k, v in per_scene[s].items():
        tot[k] += v
summary = {"totals": dict(tot), "rooms_by_anchor_count": dict(sorted(anchor_hist.items())),
           "excluded": {"rooms": len(excl_rooms), "anchors": len(excl_anchors)}, "per_scene": per_scene,
           "integrity_problems": problems[:50], "n_integrity_problems": len(problems)}
json.dump(summary, open(os.path.join(DS, "summary.json"), "w"), indent=1)
t = tot
print(f"scenes {len(per_scene)}  eligible rooms {t['eligible_rooms']}  rooms with anchors {t['rooms_with_anchors']}  "
      f"anchors {t['anchors']}  images {t['images']}  clean {t['clean_images']}  size {t['bytes'] / 2**30:.2f} GB "
      f"({t['bytes'] / max(t['images'], 1) / 1024:.1f} KB/image)")
print("rooms by anchor count:", dict(sorted(anchor_hist.items())))
print("integrity problems:", len(problems), problems[:5])
