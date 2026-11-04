"""The probe's test rooms -> probes/test_rooms.json, a sorted list of "scene/room".

About 10% of the clean rooms, spread over buildings: buildings (probes/buildings.json, see buildings.py) are visited
in a random order (seed 0) and each gives one random room, going around again only if more rooms are needed. A room is
a room name within one building, so its copies in scenes that share the building (an _int house and its _garden twin,
a shared restroom) are held out together.
linear_probe.py tests on these rooms and trains on the rest. The pretraining runs read the same file and skip these
rooms (data.exclude_rooms in the I-JEPA config, --exclude_rooms for DINO), so no model sees a test room.
Usage: python split.py"""
import collections
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(os.path.dirname(HERE), "dataset")
TEST_ROOMS = 0.10


def clean_rooms():
    """every "scene/room" with at least one clean image (not in dataset/quality_flags.json)"""
    flags = json.load(open(os.path.join(DS, "quality_flags.json")))
    out = set()
    for s in sorted(os.listdir(DS)):
        if os.path.isfile(os.path.join(DS, s, "index.jsonl")):
            for l in open(os.path.join(DS, s, "index.jsonl")):
                if l.strip():
                    r = json.loads(l)
                    if f"{s}/{r['room']}" not in flags["rooms"] and f"{s}/{r['room']}/{r['anchor']}" not in flags["anchors"]:
                        out.add(f"{s}/{r['room']}")
    return out


def pick(rooms):
    """"scene/room" names -> the sorted test rooms among them"""
    building = {s: b for b, scenes in json.load(open(os.path.join(HERE, "buildings.json"))).items() for s in scenes}
    left = collections.defaultdict(set)  # building -> room names not yet picked
    for r in rooms:
        s, name = r.split("/")
        left[building[s]].add(name)
    left = {b: sorted(v) for b, v in sorted(left.items())}
    rng = np.random.RandomState(0)
    order = [list(left)[i] for i in rng.permutation(len(left))]
    n, picked = round(TEST_ROOMS * sum(len(v) for v in left.values())), set()
    while len(picked) < n:  # one room per building, buildings in a random order; around again if there are more rooms
        for b in order:
            if left[b] and len(picked) < n:
                picked.add((b, left[b].pop(rng.randint(len(left[b])))))
    return sorted(r for r in rooms if (building[r.split("/")[0]], r.split("/")[1]) in picked)


if __name__ == "__main__":
    test = pick(clean_rooms())
    json.dump(test, open(os.path.join(HERE, "test_rooms.json"), "w"), indent=1)
    print(f"{len(test)} test rooms -> {os.path.join(HERE, 'test_rooms.json')}")
