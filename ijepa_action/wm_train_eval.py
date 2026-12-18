"""Train a world-model predictor on a frozen encoder, then evaluate it the way DINO-WM and V-JEPA 2-AC do.

Owner's request, 2026-11-10. The world-model predictor is new and separate: the run's training predictor is not used.

Model (DINO-WM / V-JEPA 2-AC, history of one view, since the data are pairs and chains, not videos):
- inputs and targets: the frozen encoder's own output features (the run's target encoder, final-layer patch tokens
  after its final LayerNorm, 16 x 16 x 384), read from the probe cache probes/cache/feat_<model>.npy. DINO-WM uses the
  encoder's normed patch tokens the same way, so inputs, targets and the existing probe heads share one space;
- the whole before view (256 tokens) in, the whole after view (256 tokens) out, no masking;
- the motion (5 numbers / action_scale) as its own token through a linear map (V-JEPA 2-AC's action tokens);
- a transformer of the training predictor's size: 6 blocks, width 384, 6 heads, learned position embeddings.
Training (V-JEPA 2-AC): L1 loss; on each chain A -> B -> C, teacher forcing (A -> B and the real B -> C) plus the
rollout loss (the predicted B -> C, gradient through the last step only); AdamW, weight decay 0.04, learning rate
warmup 5% from 7.5e-5 to 4.25e-4, constant, linear decay over the last 5%.
Data: balanced267's real pairs that have a child pair (B -> C with C != A), one random child per draw.

Evaluation, on the test-room chains of runs/pairs/wm_eval_test_rooms.npz (wm_eval_set.py):
1. latent prediction error (the training loss, L1, and MSE as in DINO-WM) at 1 step (from the real A) and 2 steps
   (rollout through the predicted B), next to the "copy the start view" error;
2. decoded rollouts (DINO-WM's decoder on predicted latents): the run's own linear probe heads
   (probes/results/<model>_heads.pt, fitted on these same features) applied to the predicted B and C, scored against
   the true depth and normals; references: the heads on the real B / C (the probe's own score) and on the start view;
3. planning (both papers' headline): CEM over the motion to minimise the L1 distance between the predicted view and the
   goal view's features (V-JEPA 2-AC's energy), horizon 1 (A -> B) and 2 (A -> C, two motions). Both papers plan with
   small steps (V-JEPA 2-AC: an L1 ball of 0.075 per action, about 13 cm), so each planned step is limited to 1 m and
   45 deg of turn and of look (--plan_dist, --plan_angle), the CEM searches that box, and the goals are the evaluation
   chains whose every step lies in it (a goal several metres away in one jump made the search fail: the true motion
   had a lower energy than the found one for 72% of goals). Open loop: there is no renderer to observe after a move,
   so no MPC replanning. Scored by where the planned motion puts the camera against the goal pose (position, turn and
   look error), success = within 0.25 m, 10 deg and 10 deg; next to the "do not move" baseline and a check of the
   search (the share of goals where the true motion has a lower energy than the planned one).
Usage: python wm_train_eval.py --model <probe model name> --steps N [--out ijepa_logs/wm/<name>] [--eval_only]
Paths only (2026-12-06, for the seed runs, evaluated on NYU HPC): WM_FEAT_DIR is the folder of feat_<model>.npy
(default probes/cache), WM_HEADS the probe heads file (default probes/results/<model>_heads.pt), WM_CACHE the folder
of index.json / depth.npy / normal.npy (default probes/cache).
Staged runs (owner, 2026-12-08: evaluate the same world-model predictor after more and more training):
--eval_at 9600,19200,28800,38400,48000 --steps 48000 trains one run and evaluates at each step after a 960-step
learning-rate decay on a copy (train_staged; the 19,200 point has exactly the schedule and batches of a plain
--steps 19200 run). With --train_only it only saves wm_predictor_<S>.pt / train_<S>.json; --eval_point S then
evaluates one saved point (results_<S>.json). The larger eval set of wm_eval_set_large.py (fixed chain and goal
lists) is read when --eval_set points to it.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from src.models.vision_transformer import Block, trunc_normal_  # noqa: E402

CACHE = os.environ.get('WM_CACHE', os.path.join(ROOT, 'probes', 'cache'))  # index.json, depth.npy, normal.npy
PAIRS = os.path.join(HERE, 'runs', 'pairs')
S = 128  # label maps
SUCCESS = {'position_m': 0.25, 'turn_deg': 10.0, 'look_deg': 10.0}


# ----------------------------------------------------------------------------------------------------------- model
class WMPredictor(nn.Module):
    def __init__(self, dim=384, depth=6, heads=6, n_tokens=256, action_dim=5):
        super().__init__()
        self.inp = nn.Linear(dim, dim)
        self.act = nn.Linear(action_dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio=4.0, qkv_bias=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        trunc_normal_(self.pos, std=0.02)
        self.apply(self._init)
        for i, blk in enumerate(self.blocks, 1):  # I-JEPA's rescale of the residual projections
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * i))
            blk.mlp.fc2.weight.data.div_(math.sqrt(2.0 * i))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, z, a):
        """z [B, 256, D] features of the current view, a [B, 5] scaled motion -> [B, 256, D] next view"""
        x = torch.cat([self.act(a)[:, None], self.inp(z)], 1) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.out(self.norm(x[:, 1:]))


class Probe(nn.Module):
    """probes/linear_probe.py's head: BatchNorm, 1 x 1 conv, bilinear to 128 x 128"""

    def __init__(self, dim, out):
        super().__init__()
        self.bn, self.conv = nn.BatchNorm2d(dim), nn.Conv2d(dim, out, 1)

    def forward(self, f):
        return F.interpolate(self.conv(self.bn(f)), size=(S, S), mode='bilinear', align_corners=False)


# ------------------------------------------------------------------------------------------------------------ data
def cache_rows(paths):
    index = json.load(open(os.path.join(CACHE, 'index.json')))
    row = {f"{r['scene']}/{r['room']}/{r['stem']}": i for i, r in enumerate(index)}
    return np.array([row[str(p)] for p in paths], np.int64)


def load_features(model):
    """the whole probe cache [29,121, 256, 384] float16 into CPU RAM (5.4 GB; on the GPU it would push this 12 GB
    card past its memory next to the training activations and the desktop, and spill)"""
    return torch.from_numpy(np.load(os.path.join(os.environ.get('WM_FEAT_DIR', CACHE), f'feat_{model}.npy')))


def gather(feats, idx, device):
    """rows of the CPU feature table -> pinned -> GPU"""
    return torch.index_select(feats, 0, torch.as_tensor(idx)).pin_memory().to(device, non_blocking=True)


def chains(before, after):
    """real pairs with a child: for each kept pair, its children (pairs B -> C, C != A) as a CSR list"""
    real = np.flatnonzero(before != after)
    b, a = before[real], after[real]
    n = int(max(b.max(), a.max())) + 1
    order = np.argsort(b, kind='stable')
    cuts = np.searchsorted(b[order], np.arange(n + 1))
    kids = [order[cuts[a[i]]:cuts[a[i] + 1]] for i in range(len(b))]
    kids = [k[a[k] != b[i]] for i, k in enumerate(kids)]
    keep = np.flatnonzero([len(k) > 0 for k in kids])
    ptr = np.r_[0, np.cumsum([len(kids[i]) for i in keep])].astype(np.int64)
    child = np.concatenate([kids[i] for i in keep]).astype(np.int64)
    return real, keep, ptr, child  # pair ids index into real; child holds indices into real


# ------------------------------------------------------------------------------------------------------- training
def lr_at(step, total, start=7.5e-5, peak=4.25e-4):
    warm, decay = int(0.05 * total), int(0.05 * total)
    if step < warm:
        return start + (peak - start) * step / max(warm, 1)
    if step >= total - decay:
        return peak * max(total - step, 0) / max(decay, 1)
    return peak


def batches(feats, rows, act, keep, ptr, child, steps, batch, device, seed, q):
    """producer thread: each step's chains A -> B -> C (a random kept pair, one random child), gathered and on the GPU"""
    gen = np.random.default_rng(seed)
    n_kids = np.diff(ptr)
    perm, pos = gen.permutation(len(keep)), 0
    for _ in range(steps):
        if pos + batch > len(perm):
            perm, pos = gen.permutation(len(keep)), 0
        sel = perm[pos:pos + batch]
        pos += batch
        p = keep[sel]
        k = child[ptr[sel] + (gen.random(batch) * n_kids[sel]).astype(np.int64)]
        z = gather(feats, np.r_[rows[0][p], rows[1][p], rows[1][k]], device)
        q.put((z[:batch], z[batch:2 * batch], z[2 * batch:], torch.from_numpy(act[p]).to(device),
               torch.from_numpy(act[k]).to(device)))


def train(model, feats, rows, act, keep, ptr, child, steps, batch, device, seed, log):
    import queue
    import threading
    opt = torch.optim.AdamW(model.parameters(), lr=7.5e-5, weight_decay=0.04)
    q = queue.Queue(maxsize=6)
    threading.Thread(target=batches, args=(feats, rows, act, keep, ptr, child, steps, batch, device, seed, q),
                     daemon=True).start()
    model.train()
    t0, hist, run = time.time(), [], np.zeros(3)
    for step in range(steps):
        zA, zB, zC, a1, a2 = q.get()
        for g in opt.param_groups:
            g['lr'] = lr_at(step, steps)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(torch.cat([zA, zB]).float(), torch.cat([a1, a2]))
            pB, pC_tf = out[:batch], out[batch:]
            pC_ro = model(pB.detach().float(), a2)  # rollout loss; gradient through the last step only
            l_tf = 0.5 * ((pB.float() - zB.float()).abs().mean() + (pC_tf.float() - zC.float()).abs().mean())
            l_ro = (pC_ro.float() - zC.float()).abs().mean()
            loss = l_tf + l_ro
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += [loss.item(), l_tf.item(), l_ro.item()]
        if (step + 1) % 200 == 0 or step + 1 == steps:
            n = 200 if (step + 1) % 200 == 0 else (step + 1) % 200
            row = {'step': step + 1, 'loss': run[0] / n, 'teacher_l1': run[1] / n, 'rollout_l1': run[2] / n,
                   'lr': lr_at(step, steps), 'minutes': round((time.time() - t0) / 60, 2)}
            hist.append(row)
            run[:] = 0
            log(f"step {row['step']}/{steps}: loss {row['loss']:.4f} (teacher {row['teacher_l1']:.4f}, rollout "
                f"{row['rollout_l1']:.4f}), {row['minutes']} min")
    return hist, time.time() - t0


# ------------------------------------------------------------------------------- staged training (owner, 2026-12-08)
def index_stream(keep, ptr, child, steps, batch, seed):
    """the exact draw sequence of batches() (same generator calls), as arrays [steps, batch] of pair / child ids"""
    gen = np.random.default_rng(seed)
    n_kids = np.diff(ptr)
    perm, pos = gen.permutation(len(keep)), 0
    P, C = np.empty((steps, batch), np.int64), np.empty((steps, batch), np.int64)
    for t in range(steps):
        if pos + batch > len(perm):
            perm, pos = gen.permutation(len(keep)), 0
        sel = perm[pos:pos + batch]
        pos += batch
        P[t] = keep[sel]
        C[t] = child[ptr[sel] + (gen.random(batch) * n_kids[sel]).astype(np.int64)]
    return P, C


def train_staged(model, feats, rows, act, keep, ptr, child, eval_at, warmup, cooldown, batch, device, seed, log,
                 on_point, start=7.5e-5, peak=4.25e-4):
    """one run with evaluations along the way: warmup, then constant learning rate; for each evaluation step S a
    branch copies the model and optimizer at S - cooldown, decays the learning rate linearly to 0 over the cooldown on
    the same batches the main run would see, and is evaluated (on_point(S, branch model, history, train seconds)); the
    main run goes on from S - cooldown at the constant rate. With warmup = cooldown = 960 the branch at 19,200 steps
    has exactly the schedule and batches of a plain --steps 19200 run (lr_at, batches())."""
    import copy
    import queue
    import threading
    eval_at = sorted(eval_at)
    assert eval_at[0] - cooldown >= warmup, 'the first evaluation must come after warmup + cooldown'
    P, C = index_stream(keep, ptr, child, eval_at[-1], batch, seed)

    def produce(t_from, t_to, q):
        for t in range(t_from, t_to):
            p, k = P[t], C[t]
            z = gather(feats, np.r_[rows[0][p], rows[1][p], rows[1][k]], device)
            q.put((z[:batch], z[batch:2 * batch], z[2 * batch:], torch.from_numpy(act[p]).to(device),
                   torch.from_numpy(act[k]).to(device)))

    def run(m, opt, t_from, t_to, lr_fn, tag, hist):
        q = queue.Queue(maxsize=6)
        threading.Thread(target=produce, args=(t_from, t_to, q), daemon=True).start()
        m.train()
        t0, acc = time.time(), np.zeros(3)
        for t in range(t_from, t_to):
            zA, zB, zC, a1, a2 = q.get()
            for g in opt.param_groups:
                g['lr'] = lr_fn(t)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = m(torch.cat([zA, zB]).float(), torch.cat([a1, a2]))
                pB, pC_tf = out[:batch], out[batch:]
                pC_ro = m(pB.detach().float(), a2)
                l_tf = 0.5 * ((pB.float() - zB.float()).abs().mean() + (pC_tf.float() - zC.float()).abs().mean())
                l_ro = (pC_ro.float() - zC.float()).abs().mean()
                loss = l_tf + l_ro
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            acc += [loss.item(), l_tf.item(), l_ro.item()]
            if (t + 1) % 200 == 0 or t + 1 == t_to:
                n = 200 if (t + 1) % 200 == 0 else (t + 1) % 200
                row = {'step': t + 1, 'loss': acc[0] / n, 'teacher_l1': acc[1] / n, 'rollout_l1': acc[2] / n,
                       'lr': lr_fn(t), 'phase': tag}
                hist.append(row)
                acc[:] = 0
                log(f"[{tag}] step {t + 1}: loss {row['loss']:.4f} (teacher {row['teacher_l1']:.4f}, rollout "
                    f"{row['rollout_l1']:.4f}), lr {row['lr']:.2e}")
        return time.time() - t0

    lr_main = lambda t: start + (peak - start) * t / warmup if t < warmup else peak
    opt = torch.optim.AdamW(model.parameters(), lr=start, weight_decay=0.04)
    t, main_hist, main_s = 0, [], 0.0
    for S in eval_at:
        main_s += run(model, opt, t, S - cooldown, lr_main, 'main', main_hist)
        t = S - cooldown
        bm = copy.deepcopy(model)
        bo = torch.optim.AdamW(bm.parameters(), lr=start, weight_decay=0.04)
        bo.load_state_dict(copy.deepcopy(opt.state_dict()))
        b_hist = []
        b_s = run(bm, bo, S - cooldown, S, lambda u, S=S: peak * (S - u) / cooldown, f'cooldown to {S}', b_hist)
        on_point(S, bm, main_hist + b_hist, main_s + b_s)
        del bm, bo
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------- evaluation
def apply_motion(pose, m):
    """pose (x, y, z cm; yaw, pitch deg) [n, 5] + motion (d_yaw, d_pitch, forward, lateral, height in m; make_run_pairs
    conventions: forward / lateral in the before camera's horizontal frame, lateral + = left) -> new pose (float)"""
    th = np.deg2rad(pose[:, 3].astype(np.float64))
    c, s = np.cos(th), np.sin(th)
    fwd, lat = m[:, 2].astype(np.float64), m[:, 3].astype(np.float64)
    out = pose.astype(np.float64).copy()
    out[:, 0] += 100 * (fwd * c - lat * s)
    out[:, 1] += 100 * (fwd * s + lat * c)
    out[:, 2] += 100 * m[:, 4]
    out[:, 3] += m[:, 0]
    out[:, 4] += m[:, 1]
    return out


def pose_error(p, goal):
    pos = np.sqrt(((p[:, :3] - goal[:, :3]) ** 2).sum(1)) / 100
    turn = np.abs((p[:, 3] - goal[:, 3] + 180) % 360 - 180)
    look = np.abs(p[:, 4] - goal[:, 4])
    ok = (pos <= SUCCESS['position_m']) & (turn <= SUCCESS['turn_deg']) & (look <= SUCCESS['look_deg'])
    return pos, turn, look, ok


def plan_summary(pos, turn, look, ok):
    return {'success': float(ok.mean()), 'position_m_mean': float(pos.mean()), 'position_m_median': float(np.median(pos)),
            'turn_deg_mean': float(turn.mean()), 'look_deg_mean': float(look.mean()), 'goals': int(len(ok))}


class LatentAcc:
    """streaming L1 / MSE over tokens and channels"""

    def __init__(self):
        self.l1, self.sq, self.n = 0.0, 0.0, 0
        self.per_item = []  # per-chain mean L1 (saved with --eval_point; does not change the means)

    def add(self, pred, true):
        d = pred.float() - true.float()
        self.l1, self.sq, self.n = self.l1 + d.abs().sum().item(), self.sq + (d ** 2).sum().item(), self.n + d.numel()
        self.per_item += d.abs().mean((1, 2)).tolist()

    def result(self):
        return {'l1': self.l1 / self.n, 'mse': self.sq / self.n}


class DecodeAcc:
    """the probe heads on features -> depth / normal metrics as in linear_probe.py (per-image depth means,
    pixel-pooled normals, median from a 0.1-deg histogram), accumulated over chunks"""

    def __init__(self, device):
        self.absrel, self.rmse, self.d1 = [], [], []
        self.ang, self.npx, self.within = 0.0, 0, np.zeros(3)
        self.hist = torch.zeros(1800, device=device)
        self.ang_img = []  # per-image mean angle (saved with --eval_point; the reported angle stays pixel-pooled)

    @torch.no_grad()
    def add(self, heads, f, gt, n_gt):
        x = f.float()
        g = int(round(x.shape[1] ** 0.5))
        x = x.transpose(1, 2).reshape(len(x), -1, g, g)
        p = heads['depth'](x)[:, 0].exp()
        ok = gt > 0
        okn = ok & (n_gt.abs().sum(1) > 0)
        w = ok.float()
        cnt = w.sum((1, 2)).clamp(min=1)
        gg = gt.clamp(min=1e-3)
        self.absrel += (((p - gg).abs() / gg * w).sum((1, 2)) / cnt).tolist()
        self.rmse += (((p - gg) ** 2 * w).sum((1, 2)) / cnt).sqrt().tolist()
        self.d1 += (((torch.maximum(p / gg, gg / p) < 1.25).float() * w).sum((1, 2)) / cnt).tolist()
        cos = (F.normalize(heads['normal'](x), dim=1) * F.normalize(n_gt, dim=1)).sum(1)
        a = torch.rad2deg(torch.acos(cos[okn].clamp(-1, 1)))
        ang_all = torch.rad2deg(torch.acos(cos.clamp(-1, 1))) * okn
        self.ang_img += (ang_all.sum((1, 2)) / okn.sum((1, 2)).clamp(min=1)).tolist()
        self.ang, self.npx = self.ang + a.sum().item(), self.npx + a.numel()
        self.within += [(a < t).sum().item() for t in (11.25, 22.5, 30)]
        self.hist += torch.histc(a, bins=1800, min=0, max=180)

    def result(self):
        med = (torch.searchsorted(self.hist.cumsum(0), self.hist.sum() / 2).item() + 0.5) / 10
        return {'abs_rel': float(np.mean(self.absrel)), 'rmse_m': float(np.mean(self.rmse)),
                'delta1': float(np.mean(self.d1)), 'mean_deg': self.ang / self.npx, 'median_deg': med,
                'within_11.25_deg': self.within[0] / self.npx, 'within_22.5_deg': self.within[1] / self.npx,
                'within_30_deg': self.within[2] / self.npx}


@torch.no_grad()
def step(model, z, a):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(z.float(), a).float()


@torch.no_grad()
def energy(model, z0, goal, x, bs=512):
    """x [g, s, horizon * 5] scaled motions from start features z0 [g, ...] -> [g, s] L1 distance between the
    rolled-out final view and the goal features [g, ...] (V-JEPA 2-AC's energy)"""
    g, s, d = x.shape
    flat = x.reshape(g * s, d)
    gi = torch.arange(g, device=x.device).repeat_interleave(s)
    out = torch.empty(g * s, device=x.device)
    for i in range(0, g * s, bs):
        idx = gi[i:i + bs]
        z = z0[idx]
        for h in range(d // 5):
            z = step(model, z, flat[i:i + bs, 5 * h:5 * h + 5])
        out[i:i + bs] = (z - goal[idx].float()).abs().mean((1, 2))
    return out.view(g, s)


@torch.no_grad()
def cem(model, z0, goal, horizon, lo, hi, std0, samples, iters, elites, gen):
    """CEM over horizon x 5 scaled motions for each start / goal, within the training motion range"""
    g, d = len(z0), 5 * horizon
    mean = torch.zeros(g, d, device=z0.device)
    std = std0.repeat(horizon)[None].expand(g, d).clone()
    lo_h, hi_h = lo.repeat(horizon), hi.repeat(horizon)
    for _ in range(iters):
        x = mean[:, None] + std[:, None] * torch.randn(g, samples, d, device=z0.device, generator=gen)
        x = torch.maximum(torch.minimum(x, hi_h), lo_h)
        e = energy(model, z0, goal, x)
        top = e.topk(elites, dim=1, largest=False).indices
        el = torch.gather(x, 1, top[..., None].expand(-1, -1, d))
        mean, std = el.mean(1), el.std(1) + 1e-4
    return mean, energy(model, z0, goal, mean[:, None])[:, 0]


def evaluate(model, heads, feats, ev, scale, act_lo, act_hi, act_std, a, device, log, items_path=None):
    t0 = time.time()
    model.eval()
    rows = cache_rows(ev['images'])
    b, af, m = ev['before'].astype(np.int64), ev['after'].astype(np.int64), ev['action']
    if 'chain_first' in ev:  # wm_eval_set_large.py: fixed chains (a seeded subset if --eval_chains is smaller)
        assert (b != af).all()
        cf, cs = ev['chain_first'].astype(np.int64), ev['chain_second'].astype(np.int64)
        pick = (np.arange(len(cf)) if a.eval_chains >= len(cf) else
                np.sort(np.random.default_rng(a.seed).choice(len(cf), size=a.eval_chains, replace=False)))
        first, second, n_chains_avail = cf[pick], cs[pick], len(cf)
    else:
        real, keep, ptr, child = chains(b, af)
        gen = np.random.default_rng(a.seed)
        pick = np.sort(gen.choice(len(keep), size=min(a.eval_chains, len(keep)), replace=False))
        first = real[keep[pick]]
        second = real[child[ptr[pick] + (gen.random(len(pick)) * np.diff(ptr)[pick]).astype(np.int64)]]
        n_chains_avail = len(keep)
    iA, iB, iC = b[first], af[first], af[second]
    f = lambda i: gather(feats, rows[i], device)
    mot = lambda e: torch.from_numpy(m[e] / scale).float().to(device)
    dep_all = np.load(os.path.join(CACHE, 'depth.npy'), mmap_mode='r')
    nor_all = np.load(os.path.join(CACHE, 'normal.npy'), mmap_mode='r')
    lab = lambda i: (torch.from_numpy(np.asarray(dep_all[rows[i]], np.float32)).to(device) / 1000,
                     torch.from_numpy(np.asarray(nor_all[rows[i]], np.float32)).to(device).permute(0, 3, 1, 2) / 127)
    lat = {k: LatentAcc() for k in ('1_step', '2_step_rollout', '2nd_step_teacher_forced', 'copy_start_1_step',
                                    'copy_start_2_step')}
    dec = {k: DecodeAcc(device) for k in ('1_step', '2_step_rollout', 'real_target_1_step', 'real_target_2_step',
                                          'copy_start_1_step', 'copy_start_2_step')}
    for s0 in range(0, len(pick), 256):
        sl = slice(s0, s0 + 256)
        zA, zB, zC = f(iA[sl]), f(iB[sl]), f(iC[sl])
        a1, a2 = mot(first[sl]), mot(second[sl])
        pB = step(model, zA, a1)
        pC_tf, pC = step(model, zB, a2), step(model, pB, a2)
        for k, (p, t) in {'1_step': (pB, zB), '2_step_rollout': (pC, zC), '2nd_step_teacher_forced': (pC_tf, zC),
                          'copy_start_1_step': (zA, zB), 'copy_start_2_step': (zA, zC)}.items():
            lat[k].add(p, t)
        dB, nB = lab(iB[sl])
        dC, nC = lab(iC[sl])
        for k, (p, d_, n_) in {'1_step': (pB, dB, nB), '2_step_rollout': (pC, dC, nC), 'real_target_1_step': (zB, dB, nB),
                               'real_target_2_step': (zC, dC, nC), 'copy_start_1_step': (zA, dB, nB),
                               'copy_start_2_step': (zA, dC, nC)}.items():
            dec[k].add(heads, p, d_, n_)
    items = {'chain_first': first, 'chain_second': second, 'img_A': iA, 'img_B': iB, 'img_C': iC,
             'room_of_image': np.unique(np.array([str(p).rsplit('/', 1)[0] for p in ev['images']]), return_inverse=True)[1]}
    for k, v in lat.items():
        items[f'latent_l1_{k}'] = np.array(v.per_item, np.float32)
    for k, v in dec.items():
        items[f'abs_rel_{k}'], items[f'delta1_{k}'] = np.array(v.absrel, np.float32), np.array(v.d1, np.float32)
        items[f'mean_deg_{k}'] = np.array(v.ang_img, np.float32)
    res = {'chains': int(len(pick)), 'chains_available': int(n_chains_avail),
           'latent': {k: v.result() for k, v in lat.items()}, 'decoded': {k: v.result() for k, v in dec.items()}}
    log(f"eval latent + decoded on {len(pick):,} chains: {time.time() - t0:.0f} s")

    # -- planning toward local goals: both papers plan with small steps (V-JEPA 2-AC caps each action at an L1 ball of
    #    0.075, about 13 cm), so each planned step stays within a.plan_dist m and a.plan_angle deg of turn and of look,
    #    the CEM searches exactly that box, and the goals are the evaluation chains whose steps all lie inside it
    pose = ev['pose']
    tg = torch.Generator(device=device).manual_seed(a.seed)
    box = np.array([a.plan_angle, a.plan_angle, a.plan_dist, a.plan_dist, 0.4], np.float32) / scale
    lo = torch.from_numpy(np.maximum(-box, act_lo)).float().to(device)
    hi = torch.from_numpy(np.minimum(box, act_hi)).float().to(device)
    sd = torch.from_numpy(np.minimum(act_std, box / 2)).float().to(device)
    local = lambda e: ((np.abs(m[e, :2]) <= a.plan_angle).all(1) & (np.sqrt((m[e, 2:4] ** 2).sum(1)) <= a.plan_dist)
                       & (np.abs(m[e, 4]) <= 0.4))
    plans = {}
    for horizon, goal_idx in ((1, iB), (2, iC)):
        if 'goal1_before' in ev:  # wm_eval_set_large.py: its own goal lists (a seeded subset if --plan_goals is smaller)
            g1b, g1a, g1m = (ev['goal1_before'].astype(np.int64), ev['goal1_after'].astype(np.int64),
                             ev['goal1_action'].astype(np.float32))
            if horizon == 1:
                st_i, go_i, tm = g1b, g1a, g1m[:, None]
            else:
                g2f, g2s = ev['goal2_first'].astype(np.int64), ev['goal2_second'].astype(np.int64)
                st_i, go_i, tm = g1b[g2f], g1a[g2s], np.stack([g1m[g2f], g1m[g2s]], 1)
            n_avail = len(st_i)
            if a.plan_goals < n_avail:
                gsel = np.sort(np.random.default_rng(a.seed + horizon).choice(n_avail, size=a.plan_goals, replace=False))
                st_i, go_i, tm = st_i[gsel], go_i[gsel], tm[gsel]
        else:
            ok_goal = local(first) & (local(second) if horizon == 2 else True)
            sel = np.flatnonzero(ok_goal)[:a.plan_goals]
            st_i, go_i = iA[sel], goal_idx[sel]
            tm = np.stack([m[first[sel]]] + ([m[second[sel]]] if horizon == 2 else []), 1)
            n_avail = int(ok_goal.sum())
        n = len(st_i)
        motions, e_plan, e_true = [], [], []
        true = (tm / scale).reshape(n, -1).astype(np.float32)
        for s0 in range(0, n, a.plan_chunk):
            z0, zg = f(st_i[s0:s0 + a.plan_chunk]), f(go_i[s0:s0 + a.plan_chunk])
            mu, e = cem(model, z0, zg, horizon, lo, hi, sd, a.cem_samples, a.cem_iters, a.cem_elites, tg)
            motions.append(mu.cpu().numpy())
            e_plan.append(e.cpu().numpy())
            e_true.append(energy(model, z0, zg, torch.from_numpy(true[s0:s0 + a.plan_chunk]).to(device)[:, None])[:, 0]
                          .cpu().numpy())
        mu = np.concatenate(motions).reshape(n, horizon, 5) * scale
        p = pose[st_i]
        for h in range(horizon):
            p = apply_motion(p, mu[:, h])
        pos, turn, look, ok = pose_error(p, pose[go_i].astype(np.float64))
        e_true = np.concatenate(e_true)
        stay_err = pose_error(pose[st_i].astype(np.float64), pose[go_i].astype(np.float64))
        stay = plan_summary(*stay_err)
        hz = f'h{horizon}_'
        items.update({hz + 'start_img': st_i, hz + 'goal_img': go_i, hz + 'pos_m': pos.astype(np.float32),
                      hz + 'turn_deg': turn.astype(np.float32), hz + 'look_deg': look.astype(np.float32),
                      hz + 'success': ok, hz + 'energy_planned': np.concatenate(e_plan).astype(np.float32),
                      hz + 'energy_true': e_true.astype(np.float32), hz + 'planned_motion': mu.astype(np.float32),
                      hz + 'stay_pos_m': stay_err[0].astype(np.float32)})
        plans[f'horizon_{horizon}'] = {**plan_summary(pos, turn, look, ok), 'no_move_baseline': stay,
                                       'local_goals_available': n_avail,
                                       'energy_planned_mean': float(np.concatenate(e_plan).mean()),
                                       'energy_true_motion_mean': float(e_true.mean()),
                                       'share_true_motion_lower_energy': float((e_true < np.concatenate(e_plan)).mean())}
        log(f"planning horizon {horizon}: success {plans[f'horizon_{horizon}']['success']:.3f}, "
            f"{time.time() - t0:.0f} s")
    res['planning'] = {**plans, 'success_rule': SUCCESS,
                       'step_box': {'turn_deg': a.plan_angle, 'look_deg': a.plan_angle, 'distance_m': a.plan_dist,
                                    'height_m': 0.4},
                       'cem': {'samples': a.cem_samples, 'iterations': a.cem_iters, 'elites': a.cem_elites,
                               'energy': 'L1 to the goal features', 'open_loop': True}}
    res['seconds'] = round(time.time() - t0, 1)
    if items_path:  # per-chain and per-goal values (for error bars and per-room means)
        np.savez_compressed(items_path, **items)
    return res


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='probe model name (probes/cache/feat_<model>.npy)')
    ap.add_argument('--label', default=None, help="the run in the owner's notation")
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--train_pairs', default=os.path.join(PAIRS, 'balanced267.npz'))
    ap.add_argument('--eval_set', default=os.path.join(PAIRS, 'wm_eval_test_rooms.npz'))
    ap.add_argument('--eval_chains', type=int, default=4096)
    ap.add_argument('--plan_goals', type=int, default=256)
    ap.add_argument('--plan_chunk', type=int, default=16)
    ap.add_argument('--cem_samples', type=int, default=256)
    ap.add_argument('--cem_iters', type=int, default=8)
    ap.add_argument('--cem_elites', type=int, default=16)
    ap.add_argument('--plan_dist', type=float, default=1.0, help='largest planned step, m (horizontal)')
    ap.add_argument('--plan_angle', type=float, default=45.0, help='largest planned turn and look per step, deg')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--time_only', type=int, default=0, help='time this many training steps and stop')
    ap.add_argument('--eval_only', action='store_true', help="evaluate the run's saved wm_predictor.pt again")
    ap.add_argument('--eval_at', default=None,
                    help='staged run (train_staged): comma-separated evaluation steps, e.g. 9600,19200,28800,38400,48000; '
                         '--steps must equal the last; writes results_<S>.json and wm_predictor_<S>.pt per step')
    ap.add_argument('--warmup', type=int, default=960, help='staged run: warmup steps (960 = 5%% of 19,200)')
    ap.add_argument('--cooldown', type=int, default=960, help='staged run: decay steps before each evaluation')
    ap.add_argument('--train_only', action='store_true',
                    help='staged run: save wm_predictor_<S>.pt and train_<S>.json at each step, evaluate later')
    ap.add_argument('--eval_point', type=int, default=0,
                    help='staged run: evaluate the saved wm_predictor_<S>.pt of a --train_only run (S = this step)')
    ap.add_argument('--result_tag', default='',
                    help='staged --eval_point: suffix of results_<S><tag>.json / items_<S><tag>.npz (e.g. _oldset)')
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, 'ijepa_logs', 'wm', a.model)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, 'log.txt'), 'a')

    def log(s):
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()

    t_start = time.time()
    device = torch.device('cuda')
    torch.manual_seed(a.seed)
    log(f"===== {a.label or a.model}: {a.steps} steps, batch {a.batch} =====")
    tp = np.load(a.train_pairs)
    scale = np.array(json.loads(str(tp['settings']))['action_scale'], np.float32)
    real, keep, ptr, child = chains(tp['before'].astype(np.int64), tp['after'].astype(np.int64))
    rows_img = cache_rows(tp['images'])
    rows = np.stack([rows_img[tp['before'][real]], rows_img[tp['after'][real]]])
    act = (tp['action'][real] / scale).astype(np.float32)
    # planner range: the training motions' full range; starting spread: their std within the 1st-99th percentiles
    act_lo, act_hi = act.min(0), act.max(0)
    act_std = np.clip(act, np.percentile(act, 1, 0), np.percentile(act, 99, 0)).std(0).astype(np.float32)
    log(f"train: {len(keep):,} pairs with a child of {len(real):,} real pairs; {int(ptr[-1]):,} chains")
    feats = load_features(a.model)
    log(f"features {tuple(feats.shape)} in RAM, {time.time() - t_start:.0f} s")
    model = WMPredictor().to(device)
    log(f"world-model predictor: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
    if a.eval_at:  # staged run: evaluate along one training run (train_staged)
        eval_at = sorted(int(x) for x in a.eval_at.split(','))
        assert a.steps == eval_at[-1], '--steps must equal the last --eval_at step'
        heads = nn.ModuleDict({'depth': Probe(384, 1), 'normal': Probe(384, 3)})
        heads.load_state_dict(torch.load(os.environ.get('WM_HEADS', os.path.join(ROOT, 'probes', 'results',
                                                                                  f'{a.model}_heads.pt')),
                                         map_location='cpu'))
        heads = heads.to(device).eval()
        ev = dict(np.load(a.eval_set))

        def train_info(S, hist, train_s):
            return {'model': a.model, 'label': a.label, 'steps': S, 'batch': a.batch, 'eval_set': a.eval_set,
                    'schedule': {'eval_at': eval_at, 'warmup': a.warmup, 'cooldown': a.cooldown,
                                 'lr': 'warmup 7.5e-5 -> 4.25e-4, constant; linear decay to 0 over the cooldown'},
                    'train_pairs_with_child': int(len(keep)), 'train_chains': int(ptr[-1]),
                    'epochs': round(S * a.batch / len(keep), 2), 'train_minutes_to_here': round(train_s / 60, 2),
                    'train_history': hist}

        def evaluate_point(S, bm, info):
            log(f"evaluating at {S} steps")
            t_ev = time.time()
            res = evaluate(bm, heads, feats, ev, scale, act_lo, act_hi, act_std, a, device, log,
                           items_path=os.path.join(out, f'items_{S}{a.result_tag}.npz'))
            report = {**info, 'eval_set': a.eval_set, 'eval_settings': {
                          'eval_chains': a.eval_chains, 'plan_goals': a.plan_goals, 'plan_chunk': a.plan_chunk,
                          'cem': [a.cem_samples, a.cem_iters, a.cem_elites], 'seed': a.seed},
                      'eval': res, 'eval_minutes': round((time.time() - t_ev) / 60, 2),
                      'peak_gpu_gb': round(torch.cuda.max_memory_reserved() / 2**30, 2)}
            with open(os.path.join(out, f'results_{S}{a.result_tag}.json'), 'w') as fh:
                json.dump(report, fh, indent=1)
            log(f"RESULT {S} {json.dumps({'decoded_1_step': res['decoded']['1_step']['abs_rel'], 'decoded_2_step': res['decoded']['2_step_rollout']['abs_rel'], 'plan_m': {k: v['position_m_mean'] for k, v in res['planning'].items() if k.startswith('horizon')}})}")

        if a.eval_point:  # evaluate one saved point of a --train_only run
            S = a.eval_point
            assert S in eval_at, '--eval_point must be one of --eval_at'
            model.load_state_dict(torch.load(os.path.join(out, f'wm_predictor_{S}.pt'), map_location=device))
            info = json.load(open(os.path.join(out, f'train_{S}.json')))
            assert info['schedule']['eval_at'] == eval_at and info['batch'] == a.batch, 'settings differ from training'
            evaluate_point(S, model, info)
        else:
            def on_point(S, bm, hist, train_s):
                torch.save(bm.state_dict(), os.path.join(out, f'wm_predictor_{S}.pt'))
                info = train_info(S, hist, train_s)
                if a.train_only:
                    with open(os.path.join(out, f'train_{S}.json.tmp'), 'w') as fh:
                        json.dump(info, fh, indent=1)
                    os.replace(os.path.join(out, f'train_{S}.json.tmp'), os.path.join(out, f'train_{S}.json'))
                    log(f"saved the predictor at {S} steps")
                else:
                    evaluate_point(S, bm, info)

            train_staged(model, feats, rows, act, keep, ptr, child, eval_at, a.warmup, a.cooldown, a.batch, device,
                         a.seed, log, on_point)
        log(f"total {round((time.time() - t_start) / 60, 2)} min")
        return
    if a.eval_only:  # re-evaluate the saved world-model predictor of an earlier run with the same settings
        model.load_state_dict(torch.load(os.path.join(out, 'wm_predictor.pt'), map_location=device))
        prev = json.load(open(os.path.join(out, 'results.json')))
        assert prev['steps'] == a.steps and prev['batch'] == a.batch, 'eval_only needs the saved run\'s steps / batch'
        hist, train_s = prev['train_history'], prev['train_minutes'] * 60
    else:
        steps = a.time_only or a.steps
        hist, train_s = train(model, feats, rows, act, keep, ptr, child, steps, a.batch, device, a.seed, log)
        if a.time_only:
            log(f"timing: {train_s / steps * 1000:.1f} ms per step; peak GPU "
                f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GB")
            return
        torch.save(model.state_dict(), os.path.join(out, 'wm_predictor.pt'))
    heads = nn.ModuleDict({'depth': Probe(384, 1), 'normal': Probe(384, 3)})
    heads_path = os.environ.get('WM_HEADS', os.path.join(ROOT, 'probes', 'results', f'{a.model}_heads.pt'))
    heads.load_state_dict(torch.load(heads_path, map_location='cpu'))
    heads = heads.to(device).eval()
    ev = dict(np.load(a.eval_set))
    res = evaluate(model, heads, feats, ev, scale, act_lo, act_hi, act_std, a, device, log)
    report = {'model': a.model, 'label': a.label, 'steps': a.steps, 'batch': a.batch,
              'train_pairs_with_child': int(len(keep)), 'train_chains': int(ptr[-1]),
              'epochs': round(a.steps * a.batch / len(keep), 2), 'train_minutes': round(train_s / 60, 2),
              'ms_per_step': round(1000 * train_s / a.steps, 1), 'train_history': hist, 'eval': res,
              'total_minutes': round((time.time() - t_start) / 60, 2),
              'peak_gpu_gb': round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    with open(os.path.join(out, 'results.json'), 'w') as f:
        json.dump(report, f, indent=1)
    log(f"RESULT {json.dumps({'label': a.label, 'latent': res['latent'], 'planning': {k: v['success'] for k, v in res['planning'].items() if k.startswith('horizon')}})}")
    log(f"total {report['total_minutes']} min; wrote {os.path.join(out, 'results.json')}")


if __name__ == '__main__':
    main()
