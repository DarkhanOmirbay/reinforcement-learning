"""S0 pilot summary and the go/no-go decision (rules fixed before the pilots ran):

* GO for full RL as the main method if the best full-RL pilot reaches >= 15 % validation success at 100k or 150k
  steps; otherwise residual RL becomes the main method (the comparison and the stages stay the same). If every
  full-RL pilot stays below 8 %, the decision is to retry once with 200 demonstrations at a 50 % batch share.
* A variant replaces the default only if it beats P_main by >= 10 points at 150k: behaviour cloning (P_main_bc),
  1 cm steps (P_step1cm), a 50 % demonstration share (P_demo50). P_nocurr is reported only.
* Stability: Q estimates and the temperature must stay finite and bounded.
Writes decision.json (read by experiments.config for every later stage) and prints the table.

    python -m anygrasp.pilots
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = ["P_main", "P_main_bc", "P_step1cm", "P_nocurr", "P_demo50"]


def load(name, runs="runs"):
    d = ROOT / runs / name / "seed0"
    ev = list(csv.DictReader(open(d / "eval.csv"))) if (d / "eval.csv").exists() else []
    prog = json.loads((d / "progress.json").read_text()) if (d / "progress.json").exists() else {}
    final = json.loads((d / "final.json").read_text()) if (d / "final.json").exists() else None
    val = {int(r["step"]) // 50_000 * 50_000: float(r["success"]) for r in ev}
    return {"val": val, "prog": prog, "final": final}


def at(p, step):
    vals = [v for s, v in p["val"].items() if s == step]
    return vals[-1] if vals else None


def stable(p):
    """False only when the diagnostics show divergence (missing diagnostics count as stable)."""
    q, alpha = p["prog"].get("q_mean"), p["prog"].get("alpha")
    bad_q = q is not None and (not math.isfinite(q) or abs(q) >= 1e3)
    bad_a = alpha is not None and not math.isfinite(alpha)
    return not (bad_q or bad_a)


def decide(runs="runs"):
    prev = json.loads((ROOT / "decision.json").read_text()) if (ROOT / "decision.json").exists() else {}
    retried = bool(prev.get("retry"))
    P = {n: load(n, runs) for n in FULL + ["P_residual"]}
    best = {n: max([v for v in (at(P[n], 100_000), at(P[n], 150_000)) if v is not None], default=None) for n in FULL}
    main150 = at(P["P_main"], 150_000) or 0.0
    gain = lambda n: (at(P[n], 150_000) or 0.0) - main150
    top = max((v for v in best.values() if v is not None), default=0.0)
    overrides, notes, retry = ({k: v for k, v in prev.get("overrides", {}).items()} if retried else {}), [], False
    if top >= 0.15:
        main = "full"
        notes.append(f"GO: best full-RL pilot {100 * top:.0f}% >= 15% -> full RL stays the main method")
    elif top < 0.08 and not retried:
        main, retry = "full", True
        overrides.update({"demo_episodes": 200, "demo_frac": 0.5})
        notes.append(f"every full-RL pilot < 8% (best {100 * top:.0f}%) -> retry once with 200 demonstrations at a 50% "
                     f"share (re-run S0 with these settings; if still < 15%, residual RL becomes main)")
    else:
        main = "residual"
        notes.append(f"best full-RL pilot {100 * top:.0f}% < 15% -> residual RL becomes the main method")
    if gain("P_main_bc") >= 0.10:
        overrides["bc_weight"] = 1.0
        notes.append(f"behaviour cloning ON (+{100 * gain('P_main_bc'):.0f} points)")
    if gain("P_step1cm") >= 0.10:
        overrides["env"] = {"step_xy": 0.01, "step_z": 0.0075}
        notes.append(f"1 cm wrist steps (+{100 * gain('P_step1cm'):.0f} points)")
    if gain("P_demo50") >= 0.10 and "demo_frac" not in overrides:
        overrides["demo_frac"] = 0.5
        notes.append(f"50% demonstration share (+{100 * gain('P_demo50'):.0f} points)")
    unstable = [n for n in FULL + ["P_residual"] if P[n]["prog"] and not stable(P[n])]
    if unstable:
        notes.append("WARNING unstable Q or temperature: " + ", ".join(unstable) + " (send this output to Claude)")
    table = ["| pilot | val 50k | val 100k | val 150k | test grid (100 ep.) | Q | alpha |", "|---|---|---|---|---|---|---|"]
    for n in FULL + ["P_residual"]:
        p = P[n]
        f = lambda v: "-" if v is None else f"{100 * v:.0f}%"
        fin = p["final"]["summary"]["success"] if p["final"] else None
        table.append(f"| {n} | {f(at(p, 50_000))} | {f(at(p, 100_000))} | {f(at(p, 150_000))} | {f(fin)} | "
                     f"{p['prog'].get('q_mean', '-')} | {p['prog'].get('alpha', '-')} |")
    dec = {"main_method": main, "overrides": overrides, "notes": notes, "retry": retry,
           "evidence": {n: {"val": P[n]["val"], "final": P[n]["final"]["summary"]["success"] if P[n]["final"] else None}
                        for n in P}}
    return dec, "\n".join(table)


def main():
    dec, table = decide()
    (ROOT / "decision.json").write_text(json.dumps(dec, indent=1))
    print(table + "\n")
    print("\n".join(f"- {n}" for n in dec["notes"]))
    print(f"\nMain method: {'FULL RL (main)' if dec['main_method'] == 'full' else 'RESIDUAL RL'}; settings for S1-S4: "
          f"{dec['overrides'] or 'defaults'} (saved to decision.json)")


if __name__ == "__main__":
    main()
