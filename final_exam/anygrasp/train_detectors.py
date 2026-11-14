"""Train the learned contact detectors D1 (CNN patch classifier) and D2 (temporal) on a patch dataset collected
over the whole table (``anygrasp.dataset``).

Split: training families only, 85% / 15% of the episodes for training / validation (by episode, never by frame).
The unseen test-2 families and the held-out lighting set are scored at the end (results/detector_training*.json);
the perception benchmark (``anygrasp.perception_bench``) evaluates the detectors inside complete rollouts.

    python -m anygrasp.train_detectors --data data/patches.npz --epochs 12                  # models/d1.pt, d2.pt
    python -m anygrasp.train_detectors --data data/patches_fixed.npz --names D2 --suffix _fixed   # d2_fixed.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .detectors import ContactNet

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    d = np.load(path)
    rgbm = d["rgbm"].astype(np.float32) / 255.0                              # (N, 8, P, P): cam0 rgbm, cam1 rgbm
    depth = d["depth"].astype(np.float32) / 127.0                            # (N, 2, P, P)
    patches = np.concatenate([rgbm[:, 0:4], depth[:, 0:1], rgbm[:, 4:8], depth[:, 1:2]], axis=1).astype(np.float16)
    meta = {k: d[k] for k in ("episode", "gt", "split", "family", "d0", "true_gap", "zone")}
    return patches, d["hist"].astype(np.float32), meta


def metrics(prob, y):
    pred = prob > 0.5
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    order = np.argsort(prob)
    ranks = np.empty(len(prob))
    ranks[order] = np.arange(1, len(prob) + 1)
    n1 = y.sum()
    auroc = (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)) if 0 < n1 < len(y) else float("nan")
    return {"precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)), "auroc": float(auroc)}


@torch.no_grad()
def predict(net, patches, hist, batch=2048):
    net.eval()
    out = [torch.sigmoid(net(torch.as_tensor(patches[i:i + batch]).float(), torch.as_tensor(hist[i:i + batch]))).numpy()
           for i in range(0, len(patches), batch)]
    return np.concatenate(out)


def train(name, hist_len, patches, hist, y, tr, va, epochs, seed, threads):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    net = ContactNet(hist_len)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    pos_weight = torch.tensor((~y[tr]).sum() / max(y[tr].sum(), 1), dtype=torch.float32)
    rng = np.random.default_rng(seed)
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        net.train()
        idx = rng.permutation(tr)
        t0 = time.time()
        for i in range(0, len(idx), 256):
            b = idx[i:i + 256]
            p = torch.as_tensor(patches[b]).float()
            if rng.random() < 0.5:                       # brightness augmentation on the RGB channels
                scale = torch.empty(len(b), 1, 1, 1).uniform_(0.7, 1.3)
                p = p.clone()
                p[:, [0, 1, 2, 5, 6, 7]] = (p[:, [0, 1, 2, 5, 6, 7]] * scale).clamp(0, 1)
            loss = F.binary_cross_entropy_with_logits(net(p, torch.as_tensor(hist[b])),
                                                      torch.as_tensor(y[b], dtype=torch.float32), pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = metrics(predict(net, patches[va], hist[va]), y[va])
        log.append({"epoch": ep + 1, "loss": loss.item(), **m, "seconds": round(time.time() - t0, 1)})
        print(f"{name} epoch {ep + 1:2d}  val F1 {m['f1']:.3f}  AUROC {m['auroc']:.3f}  ({time.time() - t0:.0f} s)",
              flush=True)
        if m["f1"] > best:
            best, best_state = m["f1"], {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches.npz")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--names", nargs="+", default=["D1", "D2"])
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    patches, hist, meta = load(ROOT / a.data)
    y = meta["gt"].astype(bool)
    train_eps = np.unique(meta["episode"][meta["split"] == "train"])
    rng = np.random.default_rng(a.seed)
    val_eps = rng.choice(train_eps, size=max(1, int(0.15 * len(train_eps))), replace=False)
    in_train = meta["split"] == "train"
    va = np.where(in_train & np.isin(meta["episode"], val_eps))[0]
    tr = np.where(in_train & ~np.isin(meta["episode"], val_eps))[0]
    print(f"samples: train {len(tr):,}  val {len(va):,}  (positives {y[tr].mean():.2f})", flush=True)
    (ROOT / "models").mkdir(exist_ok=True)
    summary = {"train_samples": int(len(tr)), "val_samples": int(len(va)), "val_episodes": int(len(val_eps)),
               "d0_val": metrics(meta["d0"][va], y[va])}
    held = {"test2": np.where(meta["split"] == "test2")[0], "light": np.where(meta["split"] == "light")[0]}
    for name in a.names:
        h = {"D1": 1, "D2": 5}[name]
        net, log = train(name, h, patches, hist, y, tr, va, a.epochs, a.seed, a.threads)
        torch.save({"state": net.state_dict(), "hist": h, "name": name + a.suffix},
                   ROOT / "models" / f"{name.lower()}{a.suffix}.pt")
        res = {"log": log, "val": metrics(predict(net, patches[va], hist[va]), y[va])}
        for k, idx in held.items():
            if len(idx):
                res[k] = metrics(predict(net, patches[idx], hist[idx]), y[idx])
        zone = meta["zone"][va]
        res["val_per_zone"] = {z: metrics(predict(net, patches[va][zone == z], hist[va][zone == z]), y[va][zone == z])
                               for z in ("inner", "edge", "corner") if (zone == z).any()}
        summary[name] = res
        print(f"{name}{a.suffix}: val F1 {res['val']['f1']:.3f}" + "".join(
            f", {k} F1 {res[k]['f1']:.3f}" for k in held if k in res) + "  per zone " + ", ".join(
            f"{z} {m['f1']:.3f}" for z, m in res["val_per_zone"].items()), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"detector_training{a.suffix}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
