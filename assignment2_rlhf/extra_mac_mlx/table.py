"""
Markdown table of eval.py results, for the report.

  python table.py 0.6B/base 0.6B/dpo 0.6B/dpo_rpo
"""

import json
import sys
from pathlib import Path

COLS = {"test_hero": "qazaqstan", "test_unseen": "new DBs",
        "test_independent": "independent, qazaqstan", "test_unseen_independent": "independent, new DBs"}


def main():
    runs = {tag: json.loads((Path("outputs/eval") / tag / "summary.json").read_text())["sets"]
            for tag in sys.argv[1:]}
    sizes = {s: v["n"] for sets in runs.values() for s, v in sets.items()}
    cols = [s for s in COLS if s in sizes]
    print("| model | " + " | ".join(f"{COLS[s]}, {sizes[s]}" for s in cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for tag, sets in runs.items():
        print(f"| {tag} | " + " | ".join(f"{100 * sets[s]['exec_acc']:.1f}" if s in sets else "" for s in cols) + " |")


if __name__ == "__main__":
    main()
