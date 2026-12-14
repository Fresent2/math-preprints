"""Reproduce the exact Yangian Ext certificates offline. Default is FULL.

Run python -B -X utf8 code/verify.py from the results directory.
With --quick only recheck the rational witnesses. With --with-legacy also
run the isolated earlier computation, in the same (quick or full) mode.
No option of this driver writes to the evidence files.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import mpmath
import sympy

if not __debug__:
    raise RuntimeError("Run without -O")
ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def report(**values):
    print(json.dumps(values, sort_keys=True, ensure_ascii=False), flush=True)


def snapshot():
    files = [
        ROOT / "ext2_blocks.json",
        ROOT / "proofs" / "乘法表.csv",
        *sorted((ROOT / "data").glob("*.json")),
        *sorted((ROOT / "code").glob("*.py")),
        ROOT / "code/requirements.txt",
        *sorted((ROOT.parent / "yangian-resonances/code").glob("*.py")),
        ROOT.parent / "yangian-resonances/data/certificate.json",
    ]
    return {p.relative_to(ROOT.parent).as_posix(): fingerprint(p) for p in files}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--with-legacy", action="store_true")
    args = ap.parse_args()
    begin = time.monotonic()
    first = snapshot()
    report(
        utc=now(),
        mode="quick" if args.quick else "full",
        legacy=args.with_legacy,
        python=platform.python_version(),
        sympy=sympy.__version__,
        mpmath=mpmath.__version__,
        platform=platform.platform(),
        hashes=first,
    )
    steps = [("code/quick.py",), ("code/witnesses.py",)]
    if not args.quick:
        steps.extend(
            ("code/" + n + ".py",)
            for n in [
                "certificate",
                "independent",
                "higher",
                "multiplication",
                "coordinates",
                "bridge",
                "controls",
                "principal",
                "resonance",
                "reflection",
                "strings",
                "transfer",
                "five",
                "contraction",
                "graded",
                "squares",
                "spectral",
                "orbit",
                "grid",
                "gridcheck",
                "neighbours",
                "neighbourcheck",
                "diamonds",
                "covariants",
            ]
        )
    if args.with_legacy:
        steps.append(("../yangian-resonances/code/verify.py",) + (("--quick",) if args.quick else ()))
    env = dict(
        os.environ,
        PYTHONOPTIMIZE="0",
        PYTHONHASHSEED="0",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONPATH", None)
    for params in steps:
        tick = time.monotonic()
        report(utc=now(), running=params)
        p = subprocess.run([sys.executable, "-B", "-X", "utf8", *params], cwd=ROOT, env=env)
        report(utc=now(), step=params, exit=p.returncode, seconds=round(time.monotonic() - tick, 4))
        if p.returncode:
            raise SystemExit(p.returncode)
    assert snapshot() == first
    report(
        utc=now(),
        status="PASS",
        steps=len(steps),
        unchanged=True,
        seconds=round(time.monotonic() - begin, 4),
        mode="quick" if args.quick else "full",
        legacy=args.with_legacy,
    )


if __name__ == "__main__":
    main()
