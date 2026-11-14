"""Run the tests without pytest: python tests/run_tests.py (from the final_exam folder)."""
import importlib.util
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    spec = importlib.util.spec_from_file_location("test_anygrasp", Path(__file__).parent / "test_anygrasp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tests = [(n, f) for n, f in vars(mod).items() if n.startswith("test_") and callable(f)]
    failed = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {name}\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed ({time.time() - t_all:.0f} s)")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
