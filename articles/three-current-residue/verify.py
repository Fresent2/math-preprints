"""Reproduce the supplied exact and numerical checks with this Python environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import sympy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional destination for a fresh JSON run record.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    checks = sorted((root / "checks").glob("*.py"))
    if len(checks) != 8:
        raise SystemExit(f"Expected 8 verification scripts, found {len(checks)}.")
    records = []
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    for path in checks:
        print(f"Running {path.name}", flush=True)
        result = subprocess.run([sys.executable, "-X", "utf8", str(path)], cwd=root,
                                env=environment, encoding="utf-8", capture_output=True)
        record = dict(script=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
        records.append(record)
        if result.returncode:
            print(result.stderr or result.stdout, file=sys.stderr)
    passed = sum(item["exit_code"] == 0 for item in records)
    report = dict(python=platform.python_version(), sympy=sympy.__version__,
                  passed=passed, total=len(checks), checks=records)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{passed}/{len(checks)} verification programs passed.")
    return int(passed != len(checks))


if __name__ == "__main__":
    sys.exit(main())

