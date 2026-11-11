"""
Execution accuracy before and after DPO. Run from the hw2/ folder.

For each question: build the training prompt, generate greedily, execute the
predicted and the gold SQL on the database, and count a hit when both return
the same rows (order-insensitive, floats rounded).

  python eval.py --tag base                                   # 4-bit model, no adapter
  python eval.py --tag dpo --adapter outputs/dpo              # + LoRA adapter from dpo.py
  ... --sets test_hero        # subset of the test sets
  ... --n 50                  # first 50 questions per set (quick check)

Outputs: outputs/eval/<tag>/<set>.jsonl (every prediction with its verdict) and
outputs/eval/<tag>/summary.json; the table is printed.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from mlx_lm import batch_generate, load

from common import execution_match, extract_sql, load_jsonl, prompt_text

SETS = ["test_hero", "test_unseen", "test_independent", "test_unseen_independent"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B-4bit")
    ap.add_argument("--adapter", help="LoRA adapter directory written by dpo.py")
    ap.add_argument("--tag", required=True, help="name of this evaluation run")
    ap.add_argument("--sets", nargs="*", default=SETS)
    ap.add_argument("--n", type=int, help="limit questions per set")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32, help="sequences decoded in parallel")
    args = ap.parse_args()

    model, tok = load(args.model, adapter_path=args.adapter)
    out_dir = Path("outputs/eval") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"model": args.model, "adapter": args.adapter, "sets": {}}
    for name in args.sets:
        rows = load_jsonl(name)[: args.n]
        prompts = [tok.encode(prompt_text(tok, r["db"], r["question"]), add_special_tokens=False)
                   for r in rows]
        t0 = time.time()
        texts = batch_generate(model, tok, prompts, max_tokens=args.max_new_tokens,
                               completion_batch_size=args.batch_size).texts
        secs = time.time() - t0

        hits, runs, per_db = 0, 0, defaultdict(lambda: [0, 0])
        with (out_dir / f"{name}.jsonl").open("w") as f:
            for r, t in zip(rows, texts):
                pred = extract_sql(t)
                ok, why = execution_match(r["db"], pred, r["sql"])
                hits += ok
                runs += not why.startswith("pred failed")
                per_db[r["db"]][0] += ok
                per_db[r["db"]][1] += 1
                f.write(json.dumps({**r, "pred": pred, "match": ok, "why": why, "raw": t[:500]},
                                   ensure_ascii=False) + "\n")
        n = len(rows)
        summary["sets"][name] = {"n": n, "exec_acc": hits / n, "runs": runs / n,
                                 "per_db": {d: v[0] / v[1] for d, v in per_db.items()}, "seconds": secs}
        per = "  ".join(f"{d} {v[0]}/{v[1]}" for d, v in per_db.items()) if len(per_db) > 1 else ""
        print(f"{name:<24} n={n:<4} exec_acc {hits / n:6.1%}   runs {runs / n:6.1%}   "
              f"({secs:.0f}s) {per}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
