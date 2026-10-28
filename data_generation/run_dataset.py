"""Generate the dataset: generate_scene.py once per scene (one process each), relaunched after native crashes
or stalls, within a time budget. This script itself does not import omnigibson.

Budget: before each scene, the anchors per room for that scene are the most (<= DS_ANCHORS) for which the
generation time spent so far plus the predicted time of every remaining scene fits DS_BUDGET_H. Prediction per
scene = load time (DS_LOAD_BASE_S + DS_LOAD_PER_OBJ_S x objects, rescaled by measured/predicted so far)
+ rooms x anchors x views per anchor (measured, incl. rejected views) x seconds per view (measured).
Generation time is wall-clock time of this supervisor while it runs scenes (kept in run_state.json across restarts).

DS_WORKERS (2) scene processes run side by side: scene loading is CPU-bound (GPU idle) and one process needs ~6 GB RAM
and ~4 GB GPU memory, so a large scene is paired with small ones (a scene starts only if its object count plus the
other worker's stays <= DS_PAIR_MAX_OBJECTS, 1500). Predictions of the remaining time are divided by DS_PARALLEL_EFF.

Usage: python run_dataset.py [scene ...]     (default: every scene)
Scenes run largest first (most objects = slowest load), so the load model is calibrated early.
Env: DS_OUT (dataset), DS_BUDGET_H (9), DS_ANCHORS (10), DS_LOAD_BASE_S (10), DS_LOAD_PER_OBJ_S (1.15),
DS_VIEW_S (0.3), DS_VIEWS_PER_ANCHOR (19), DS_STALL_MIN (20), DS_MAX_LAUNCHES (5), DS_WORKERS (2),
DS_PAIR_MAX_OBJECTS (1500), DS_PARALLEL_EFF (1.6)."""
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, os.environ.get("DS_OUT", "dataset"))
os.makedirs(OUT, exist_ok=True)
BUDGET_S = float(os.environ.get("DS_BUDGET_H", "9")) * 3600
MAX_ANCHORS = int(os.environ.get("DS_ANCHORS", "10"))
STALL_S = float(os.environ.get("DS_STALL_MIN", "20")) * 60
MAX_LAUNCHES = int(os.environ.get("DS_MAX_LAUNCHES", "5"))
SCENES_ROOT = os.path.join(os.environ["OMNIGIBSON_DATA_PATH"], "behavior-1k-assets", "scenes")
STATE_P = os.path.join(OUT, "run_state.json")
LOAD_BASE_S = float(os.environ.get("DS_LOAD_BASE_S", "10"))      # Rs_int / Wainscott_0_int with gm.VISUAL_ONLY
LOAD_PER_OBJ_S = float(os.environ.get("DS_LOAD_PER_OBJ_S", "1.15"))
WORKERS = int(os.environ.get("DS_WORKERS", "2"))
PAIR_MAX = int(os.environ.get("DS_PAIR_MAX_OBJECTS", "1500"))
PAR_EFF = float(os.environ.get("DS_PARALLEL_EFF", "1.6")) if WORKERS > 1 else 1.0
LOCK = threading.RLock()


def log(m):
    line = f"{time.strftime('%H:%M:%S')} {m}"
    with LOCK:
        print(line, flush=True)
        with open(os.path.join(OUT, "events.log"), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def scene_table():
    """{scene: {rooms, objects}} -- eligible rooms from the planner (cached; the plan is deterministic)."""
    p = os.path.join(OUT, "scene_table.json")
    if os.path.exists(p):
        return json.load(open(p))
    sys.path.insert(0, HERE)
    from dataset_lib import ROOM_MIN_ANCHORS, plan_scene
    tab = {}
    for s in sorted(os.listdir(SCENES_ROOT)):
        rooms = plan_scene(os.path.join(SCENES_ROOT, s), s)
        n_obj = len(json.load(open(os.path.join(SCENES_ROOT, s, "json", f"{s}_best.json")))["objects_info"]["init_info"])
        tab[s] = {"rooms": sum(r["capacity"] >= ROOM_MIN_ANCHORS for r in rooms), "objects": n_obj}
    json.dump(tab, open(p, "w"), indent=1)
    return tab


state = json.load(open(STATE_P)) if os.path.exists(STATE_P) else {
    "gen_seconds": 0.0, "load_pred_s": 0.0, "load_real_s": 0.0, "views": 0, "view_seconds": 0.0, "images": 0}


RUN_T0, RUN_BASE = time.time(), state["gen_seconds"]


def used_s():
    return RUN_BASE + time.time() - RUN_T0


def save_state():
    with LOCK:
        state["gen_seconds"] = used_s()
        json.dump(state, open(STATE_P, "w"), indent=1)


def load_pred(objects):
    base = LOAD_BASE_S + LOAD_PER_OBJ_S * objects
    return base * (state["load_real_s"] / state["load_pred_s"] if state["load_pred_s"] > 0 else 1.0)


def view_s(objects=None):
    """Seconds per rendered view. Renders get slower with scene size (0.24 s at 205 objects, 0.65 s at 1328), so once
    two scene sizes are measured this is a views-weighted least-squares line in the object count."""
    pts = list(state.get("scene_views", {}).values())  # [objects, views, seconds] per finished scene
    # only once the measured scenes span >= 300 objects (two scenes 17 objects apart once gave a slope 8x too steep,
    # 7.4 h predicted instead of ~4 h), and with the slope clamped to [0, 1 ms/object]
    if objects is not None and len(pts) >= 2 and max(p[0] for p in pts) - min(p[0] for p in pts) >= 300:
        w = [p[1] for p in pts]
        x = [p[0] for p in pts]
        y = [p[2] / p[1] for p in pts]
        sw = sum(w)
        mx, my = sum(wi * xi for wi, xi in zip(w, x)) / sw, sum(wi * yi for wi, yi in zip(w, y)) / sw
        b = sum(wi * (xi - mx) * (yi - my) for wi, xi, yi in zip(w, x, y)) / sum(wi * (xi - mx) ** 2 for wi, xi in zip(w, x))
        b = min(max(b, 0.0), 0.001)
        return max(0.1, my + b * (objects - mx))
    return state["view_seconds"] / state["views"] if state["views"] else float(os.environ.get("DS_VIEW_S", "0.3"))


def views_per_anchor():
    return state["views"] / (state["images"] / 17) if state["images"] else float(os.environ.get("DS_VIEWS_PER_ANCHOR", "19"))


def predict(scenes, tab, anchors):
    return sum(load_pred(tab[s]["objects"]) + tab[s]["rooms"] * anchors * views_per_anchor() * view_s(tab[s]["objects"])
               for s in scenes) / PAR_EFF


def scene_complete(s):
    p = os.path.join(OUT, s, "progress.txt")
    return os.path.exists(p) and open(p).read().rstrip().endswith("DONE")


def kill_tree(proc):
    subprocess.call(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_scene(s, anchors, objects):
    sdir = os.path.join(OUT, s)
    os.makedirs(sdir, exist_ok=True)
    skip_p = os.path.join(sdir, "crash_skips.json")
    glog = os.path.join(sdir, "generate.log")
    # scene import logs nothing for minutes (~26 min for 1328 objects): until "scene loaded" the limit is the load time
    load_limit = max(STALL_S, 3 * load_pred(objects) + 600)
    for launch in range(MAX_LAUNCHES):
        env = dict(os.environ, DS_SCENE=s, DS_OUT=os.path.relpath(OUT, HERE), DS_ANCHORS=str(anchors), DS_SKIP_FILE=skip_p)
        run_log = os.path.join(sdir, f"run_{launch}.log")
        g0 = os.path.getsize(glog) if os.path.exists(glog) else 0
        t0 = time.time()
        with open(run_log, "w", encoding="utf-8", errors="replace") as fh:
            proc = subprocess.Popen([sys.executable, os.path.join(HERE, "generate_scene.py")], cwd=HERE, env=env,
                                    stdout=fh, stderr=subprocess.STDOUT)
            stalled = False
            while proc.poll() is None:
                time.sleep(10)
                loaded = False
                if os.path.exists(glog):
                    with open(glog, "rb") as g:
                        g.seek(g0)
                        loaded = b"scene loaded in" in g.read()
                last = max(os.path.getmtime(p) for p in (run_log, os.path.join(sdir, "progress.txt"), glog)
                           if os.path.exists(p))
                if (loaded and time.time() - last > STALL_S) or (not loaded and time.time() - t0 > load_limit):
                    stalled = True
                    kill_tree(proc)
                    proc.wait()
        save_state()
        if scene_complete(s):
            return True
        lines = [l for l in open(os.path.join(sdir, "progress.txt")).read().split("\n") if l] if os.path.exists(
            os.path.join(sdir, "progress.txt")) else []
        what = "STALL" if stalled else f"CRASH exit={proc.returncode}"
        if lines and lines[-1].startswith("BEGIN "):
            key = lines[-1][len("BEGIN "):]
            skips = json.load(open(skip_p)) if os.path.exists(skip_p) else []
            skips.append(key)
            json.dump(skips, open(skip_p, "w"), indent=1)
            log(f"{what} {s} while rendering {key} -> skipped, relaunching")
        else:
            log(f"{what} {s} outside a candidate (loading?) -> relaunching (see {run_log})")
    log(f"GAVE_UP {s} after {MAX_LAUNCHES} launches")
    return False


def account(s):
    """Fold a finished scene's timing into the cost model."""
    sdir = os.path.join(OUT, s)
    rows = [json.loads(l) for l in open(os.path.join(sdir, "timing.jsonl")) if l.strip()] if os.path.exists(
        os.path.join(sdir, "timing.jsonl")) else []
    loads = [r for r in rows if r["event"] == "load"]
    if loads:
        state["load_real_s"] += loads[-1]["seconds"]
        state["load_pred_s"] += LOAD_BASE_S + LOAD_PER_OBJ_S * loads[-1]["objects"]
    rooms = [r for r in rows if r["event"] == "room"]
    for r in rooms:
        state["views"] += r["views_rendered"]
        state["view_seconds"] += r["seconds"]
        state["images"] += r["new_images"]
    if rooms and loads:
        state.setdefault("scene_views", {})[s] = [loads[-1]["objects"], sum(r["views_rendered"] for r in rooms),
                                                  sum(r["seconds"] for r in rooms)]
    save_state()


if __name__ == "__main__":
    if os.name == "nt":  # keep the machine from idle-sleeping while this process runs (reset when it exits)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    tab = scene_table()
    scenes = sys.argv[1:] or sorted(tab)
    done = [s for s in scenes if scene_complete(s)]
    queue = sorted((s for s in scenes if s not in done), key=lambda s: -tab[s]["objects"])
    log(f"RUN_START {len(queue)} scenes to do ({len(done)} already complete), budget {BUDGET_S / 3600:.1f} h, "
        f"{used_s() / 3600:.2f} h used, {WORKERS} workers")
    running = {}

    def worker(w):
        while True:
            with LOCK:
                if not queue:
                    return
                other = sum(o for k, o in running.items() if k != w)
                pick = next((s for s in queue if other == 0 or tab[s]["objects"] + other <= PAIR_MAX), None)
                if pick is not None:
                    queue.remove(pick)
                    running[w] = tab[pick]["objects"]
                    left = BUDGET_S - used_s()
                    anchors = MAX_ANCHORS
                    while anchors > 1 and predict([pick] + queue, tab, anchors) > left:
                        anchors -= 1
                    log(f"SCENE_START {pick} worker={w} rooms={tab[pick]['rooms']} objects={tab[pick]['objects']} "
                        f"anchors/room={anchors} predicted remaining {predict([pick] + queue, tab, anchors) / 3600:.2f} h "
                        f"of {left / 3600:.2f} h left (view {view_s(tab[pick]['objects']):.3f}s, "
                        f"{views_per_anchor():.1f} views/anchor, "
                        f"load x{state['load_real_s'] / state['load_pred_s'] if state['load_pred_s'] else 1.0:.2f})")
            if pick is None:  # everything left is too big to run next to the other worker's scene
                time.sleep(20)
                continue
            ok = run_scene(pick, anchors, tab[pick]["objects"])
            with LOCK:
                running.pop(w, None)
                if ok:
                    account(pick)
                save_state()

    threads = []
    for w in range(WORKERS):
        threads.append(threading.Thread(target=worker, args=(w,)))
        threads[-1].start()
        time.sleep(30)  # stagger the Isaac Sim start-ups
    for t in threads:
        t.join()
    save_state()
    log(f"ALL_DONE generation time {state['gen_seconds'] / 3600:.2f} h, {state['images']} images")
