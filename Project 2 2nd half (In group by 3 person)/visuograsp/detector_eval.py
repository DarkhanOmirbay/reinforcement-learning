"""Evaluation of the D0 detector on the contact dataset (brief 5.4): precision, recall, F1, AUROC, ECE, false-contact
rate and detection delay, split by object family (train vs unseen test-2) and by visibility; an offline sweep of the
confirmation rule (K and hysteresis, a preview of E3).

    python -m visuograsp.detector_eval --data data/contacts_draft.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .objects import TEST2_FAMILIES, TRAIN_FAMILIES
from .perception import Confirmation, DepthGapDetector

ROOT = Path(__file__).resolve().parent.parent


def prf(pred, y):
    tp, fp, fn, tn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "false_contact_rate": fp / max(fp + tn, 1), "n_pos": int(y.sum()), "n": int(len(y))}


def auroc(y, s):
    order = np.argsort(s, kind="mergesort")
    _, inv, cnt = np.unique(s[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(s))
    ranks[order] = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(prob, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - prob[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def sequences(d):
    """(episodes, T, 4) arrays of probability, confirmed flag and ground truth."""
    ep = d["episode"].astype(int)
    n_ep, T = ep.max() + 1, int(d["t"].max()) + 1
    shape = (n_ep, T, 4)
    return (d["prob"].reshape(shape), d["confirmed"].reshape(shape) > 0.5, d["gt"].reshape(shape) > 0.5,
            d["family"].reshape(shape)[:, 0, 0])


def confirm_offline(prob, k_on, m_off, hysteresis=True):
    out = np.zeros(prob.shape, bool)
    for e in range(prob.shape[0]):
        c = Confirmation(4, k_on, m_off, p_on=0.5, p_off=0.3 if hysteresis else 0.5)
        if not hysteresis:
            c.m_off = 1
        for t in range(prob.shape[1]):
            out[e, t] = c.update(prob[e, t])
    return out


def delays(conf, gt, max_wait=15):
    """Frames from each ground-truth contact onset to the first confirmation (missed if none within max_wait)."""
    ds, missed = [], 0
    for e in range(gt.shape[0]):
        for i in range(4):
            g = gt[e, :, i]
            onsets = np.where(g & ~np.r_[False, g[:-1]])[0]
            for o in onsets:
                hit = np.where(conf[e, o:o + max_wait, i])[0]
                if len(hit):
                    ds.append(int(hit[0]))
                else:
                    missed += 1
    return (float(np.mean(ds)) if ds else float("nan")), missed / max(len(ds) + missed, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/contacts_draft.npz")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    d = dict(np.load(ROOT / a.data))
    out = ROOT / a.out
    out.mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    gt = d["gt"] > 0.5
    raw = d["prob"] > 0.5
    conf = d["confirmed"] > 0.5
    score = np.where(np.isfinite(d["gap"]), -d["gap"], -1.0)
    split = d["split"]
    det = DepthGapDetector()
    res = {"rows": int(len(gt)), "episodes": int(d["episode"].max() + 1), "positive_rate": float(gt.mean()),
           "gap_threshold_m": det.gap_threshold, "overall": {}, "by_split": {}, "by_family": {}, "by_visibility": {}}
    for name, m in [("all", np.ones_like(gt)), ("train", split == "train"), ("test2", split == "test2")]:
        res["by_split"][name] = {"raw": prf(raw[m], gt[m]), "confirmed": prf(conf[m], gt[m]),
                                 "auroc": auroc(gt[m], score[m]), "ece": ece(d["prob"][m], gt[m])}
    for f in TRAIN_FAMILIES + TEST2_FAMILIES:
        m = d["family"] == f
        res["by_family"][f] = {"raw_f1": prf(raw[m], gt[m])["f1"], "confirmed_f1": prf(conf[m], gt[m])["f1"],
                               "auroc": auroc(gt[m], score[m])}
    near = 0.01
    vw = np.isfinite(d["gap_wrist"]) & (d["gap_wrist"] < near)
    vs = np.isfinite(d["gap_side"]) & (d["gap_side"] < near)
    for name, m in [("palm camera sees the pad region", vw), ("side camera only", ~vw & vs), ("neither (occluded)", ~vw & ~vs)]:
        res["by_visibility"][name] = {**prf(raw[m], gt[m]), "share_of_gt_contacts": float((gt & m).sum() / gt.sum())}
    # threshold sweep (precision-recall of the raw gap test)
    ths = np.linspace(0.0, 0.010, 21)
    pr = [prf(np.isfinite(d["gap"]) & (d["gap"] < th), gt) for th in ths]
    res["threshold_sweep"] = [{"threshold_mm": round(1000 * th, 2), "precision": p["precision"], "recall": p["recall"],
                               "f1": p["f1"]} for th, p in zip(ths, pr)]
    # confirmation sweep
    prob_s, conf_s, gt_s, fam_s = sequences(d)
    sweep = []
    for hyst in (True, False):
        for k in range(1, 6):
            c = confirm_offline(prob_s, k, 3 if hyst else 1, hyst)
            m = prf(c.ravel(), gt_s.ravel())
            dl, miss = delays(c, gt_s)
            sweep.append({"K": k, "hysteresis": hyst, "f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
                          "false_contact_rate": m["false_contact_rate"], "mean_delay_frames": dl, "missed_onsets": miss})
    res["confirmation_sweep"] = sweep
    dl, miss = delays(conf_s, gt_s)
    res["overall"] = {"confirmed_mean_delay_frames": dl, "confirmed_missed_onsets": miss}
    fp, fn, tg = raw & ~gt, ~raw & gt, d["true_gap"]
    res["error_analysis"] = {
        "false_positives": int(fp.sum()),
        "fp_share_touching_below_0.2N": float((tg[fp] <= 0.0005).mean()),   # geometric contact, force label negative
        "fp_share_within_2mm": float((tg[fp] <= 0.002).mean()),
        "fp_share_beyond_5mm": float((tg[fp] > 0.005).mean()),
        "false_negatives": int(fn.sum()),
        "fn_share_occluded": float((~np.isfinite(d["gap"][fn]) | (d["gap"][fn] > 0.01)).mean()),
        "f1_vs_geometric_label": prf(raw, tg <= 0.0005)["f1"]}
    gap_err = (d["gap"] - d["true_gap"])[np.isfinite(d["gap"]) & (d["true_gap"] < 0.01)]
    res["gap_error_mm_quantiles"] = {q: float(1000 * np.quantile(gap_err, q)) for q in (0.1, 0.5, 0.9)}
    (out / "detector_d0.json").write_text(json.dumps(res, indent=2, default=float))

    # ---- figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    m = np.isfinite(d["gap"]) & (d["true_gap"] < 0.02)
    ax.hexbin(1000 * d["true_gap"][m], 1000 * d["gap"][m], gridsize=45, bins="log", cmap="Blues", extent=(-6, 20, -6, 30))
    ax.plot([-6, 20], [-6, 20], "k--", lw=1)
    ax.axhline(1000 * det.gap_threshold, color="r", lw=1, label=f"threshold {1000 * det.gap_threshold:.0f} mm")
    ax.set_xlabel("true pad-object distance (mm, simulator)")
    ax.set_ylabel("D0 estimated gap (mm, from depth + mask)")
    ax.set_title("(a) D0 gap estimate vs truth (median error "
                 f"{res['gap_error_mm_quantiles'][0.5]:+.1f} mm)", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for name, color in (("all", "k"), ("train", "tab:blue"), ("test2", "tab:orange")):
        mm = {"all": np.ones_like(gt), "train": split == "train", "test2": split == "test2"}[name]
        p = [prf(np.isfinite(d["gap"][mm]) & (d["gap"][mm] < th), gt[mm]) for th in ths]
        ax.plot([q["recall"] for q in p], [q["precision"] for q in p], "-o", ms=3, color=color,
                label=f"{name} (AUROC {res['by_split'][name]['auroc']:.2f})")
        cf = res["by_split"][name]["confirmed"]
        ax.plot(cf["recall"], cf["precision"], "*", ms=14, color=color, mec="k")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) gap-threshold sweep 0-10 mm; star = deployed (4 mm + K = 3)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1, 0]
    fams = TRAIN_FAMILIES + TEST2_FAMILIES
    x = np.arange(len(fams))
    ax.bar(x - 0.2, [res["by_family"][f]["raw_f1"] for f in fams], 0.4, label="raw D0", color="0.6")
    ax.bar(x + 0.2, [res["by_family"][f]["confirmed_f1"] for f in fams], 0.4, label="confirmed (K = 3)",
           color=["tab:blue"] * len(TRAIN_FAMILIES) + ["tab:orange"] * len(TEST2_FAMILIES))
    ax.axvline(len(TRAIN_FAMILIES) - 0.5, color="k", lw=0.8, ls=":")
    ax.set_xticks(x, fams, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 per fingertip-frame")
    ax.set_title("(c) F1 by family: train (blue) | unseen test-2 (orange)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1, 1]
    for hyst, ls in ((True, "-"), (False, "--")):
        rows = [s for s in sweep if s["hysteresis"] == hyst]
        ax.plot([s["K"] for s in rows], [s["f1"] for s in rows], "o" + ls, color="tab:blue",
                label=f"F1, {'with' if hyst else 'without'} hysteresis")
        ax.plot([s["K"] for s in rows], [s["false_contact_rate"] * 5 for s in rows], "s" + ls, color="tab:red",
                label=f"false-contact rate x5, {'with' if hyst else 'without'} hysteresis")
    ax2 = ax.twinx()
    rows = [s for s in sweep if s["hysteresis"]]
    ax2.plot([s["K"] for s in rows], [s["mean_delay_frames"] for s in rows], "^:", color="tab:green",
             label="detection delay (with hysteresis)")
    ax2.set_ylabel("mean detection delay (frames at 20 Hz)", color="tab:green")
    ax.set_xlabel("K (consecutive frames to confirm)")
    ax.set_xticks(range(1, 6))
    ax.set_ylim(0, 1)
    ax.set_title("(d) confirmation rule sweep (offline, same rollouts)", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    fig.suptitle(f"D0 depth-gap detector on {res['episodes']} scripted episodes, {res['rows']:,} fingertip-frames "
                 f"({100 * res['positive_rate']:.0f}% in contact)", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "detector_d0.png", dpi=130)
    plt.close(fig)

    s = res["by_split"]
    lines = ["| split | precision | recall | F1 | false-contact rate | AUROC | ECE |", "|---|---|---|---|---|---|---|"]
    for name in ("all", "train", "test2"):
        for kind in ("raw", "confirmed"):
            q = s[name][kind]
            lines.append(f"| {name}, {kind} | {q['precision']:.3f} | {q['recall']:.3f} | {q['f1']:.3f} | "
                         f"{q['false_contact_rate']:.3f} | {s[name]['auroc']:.3f} | {s[name]['ece']:.3f} |")
    (out / "detector_d0.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("delay (frames)", round(dl, 2), "missed onsets", round(miss, 3))
    for k, v in res["by_visibility"].items():
        print(f"{k:32s} F1 {v['f1']:.3f}  share of GT contacts {v['share_of_gt_contacts']:.2f}")


if __name__ == "__main__":
    main()
