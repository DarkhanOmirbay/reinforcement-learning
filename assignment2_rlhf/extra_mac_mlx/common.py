"""
Shared pieces of HW2: data paths, the prompt, SQL extraction and the
execution-match metric. Adapted from the course repo (scripts/sql_prompt.py,
data/sqlutil.py) so that this folder runs on its own.

One example is one chat conversation:
    system    : instructions + the CREATE TABLE text of the database
    user      : the Kazakh question
    assistant : the SQL query, nothing else, then <|im_end|>

We start from the *instruct* Qwen3 (not -Base): its chat tokens are trained, so
it can emit <|im_end|> and stop without an SFT stage first. Thinking is switched
off (`enable_thinking=False`): the template then inserts an empty think block
and the model answers directly.
"""

import json
import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

HW = Path(__file__).resolve().parent
DATA = HW / "data"
END = "<|im_end|>"             # end of the assistant turn; the model learns to emit it after the SQL

SYSTEM = """You translate questions written in Kazakh into SQLite queries for the database below.
Reply with one SQL query and nothing else. String values must use the exact spellings given in the schema comments.

{schema}"""


def load_jsonl(name: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text().splitlines()]


def db_file(db: str) -> Path:
    return DATA / "db" / f"{db}.sqlite"


@lru_cache(maxsize=None)
def schema_text(db: str) -> str:
    return (DATA / "db" / f"{db}.schema.sql").read_text().strip()


def clean_sql(sql: str) -> str:
    """Canonical form of a gold query: one statement, no trailing semicolon."""
    return sql.strip().rstrip(";").strip()


def prompt_text(tok, db: str, question: str) -> str:
    """The exact string the model sees before it starts writing SQL."""
    msgs = [{"role": "system", "content": SYSTEM.format(schema=schema_text(db))},
            {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def extract_sql(generation: str) -> str:
    """Turn a raw generation into one SQL statement: drop code fences and think
    blocks, stop at the end-of-turn token or the first semicolon."""
    t = generation.split(END)[0].split("<|endoftext|>")[0]
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL)
    m = re.search(r"```(?:sql)?\s*(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        t = m.group(1)
    t = re.sub(r"^(\s*--[^\n]*\n)+", "", t.strip())  # leading "-- comment" lines
    t = t.strip()
    if ";" in t:
        t = t.split(";")[0]
    return t.strip()


# --- executing SQL ---------------------------------------------------------------
# Generated SQL is untrusted: read-only connection, a single SELECT/WITH only, a
# time limit (runaway CROSS JOIN) and a cap on the rows fetched.

_SELECT_RE = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


def execute(db_path, sql: str, timeout_s: float = 5.0, max_rows: int = 1000):
    """Run one SELECT. Returns (True, rows) or (False, error_message)."""
    body = sql.strip().rstrip(";").strip()
    if not _SELECT_RE.match(body) or ";" in body:
        return False, "not a single SELECT statement"
    con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s
    # SQLite calls this every N virtual-machine steps; a non-zero return aborts the query.
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        rows = con.execute(sql).fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return False, f"more than {max_rows} rows"
        return True, rows
    except sqlite3.OperationalError as e:
        return False, "timeout" if "interrupted" in str(e) else str(e)
    except Exception as e:  # noqa: BLE001  (anything else: report, never crash the caller)
        return False, f"{type(e).__name__}: {e}"
    finally:
        con.close()


def normalize(rows):
    """Order-insensitive canonical form: sort rows, round floats to 2 decimals."""
    def norm(v):
        return round(v, 2) if isinstance(v, float) else v
    return sorted((tuple(norm(v) for v in r) for r in rows), key=repr)


def execution_match(db: str, pred_sql: str, gold_sql: str):
    """The metric: does the predicted query return the same rows as the gold one?
    Returns (match: bool, detail: str)."""
    ok_g, gold = execute(db_file(db), gold_sql)
    if not ok_g:
        return False, f"gold failed: {gold}"
    ok_p, pred = execute(db_file(db), pred_sql)
    if not ok_p:
        return False, f"pred failed: {pred}"
    same = normalize(pred) == normalize(gold)
    return same, "match" if same else "different result"
