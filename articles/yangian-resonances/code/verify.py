"""Reproduce the certificate without modifying the released files.
Optional --quick checks only the independent audit of the stored output.
"""

import json, sys, os, subprocess, time, hashlib, argparse, platform, datetime
from pathlib import Path
import sympy, mpmath

if not __debug__:
    raise RuntimeError("Run Python without -O.")
here = Path(__file__).resolve().parent
data = here.parent / "data"
mission = 6


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def canonical(o):
    blob = json.dumps(
        o, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


def replay(cmd, target):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONOPTIMIZE="0", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    tick = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", cmd], env=env, cwd=here, capture_output=True
    )
    seconds = time.monotonic() - tick
    if proc.returncode:
        sys.stderr.buffer.write(proc.stderr)
        raise SystemExit(proc.returncode)
    expect = json.loads((data / target).read_text("utf8"))
    obj = json.loads(proc.stdout.decode("utf8"))
    if canonical(expect) != canonical(obj):
        diff = [k for k in sorted(set(obj) | set(expect)) if expect.get(k) != obj.get(k)]
        raise ValueError((cmd, "certificate mismatch", diff))
    return dict(
        program=cmd,
        compared_to=target,
        seconds=round(seconds, 6),
        exit=proc.returncode,
        canonical_sha256=canonical(obj),
        result="MATCH",
        diagnostics=proc.stderr.decode("utf8", "replace").strip().splitlines(),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--quick", action="store_true")
    args = cli.parse_args()
    begin = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    hashes = {f.name: sha(f) for f in sorted(here.glob("*")) if f.suffix in (".py", ".txt")}
    initial = json.loads((data / "initial_run.json").read_text("utf8"))
    for file, digest in initial["sources"].items():
        if file not in ("verify.py", "tests.py") and hashes.get(file) != digest:
            raise ValueError(("solver source mismatch", file))
    if sha(data / "certificate.json") != initial["file_sha256"]:
        raise ValueError("stored file mismatch")
    steps = []
    if not args.quick:
        steps.append(replay("run.py", "certificate.json"))
    steps.append(replay("tests.py", "independent.json"))
    print(
        json.dumps(
            dict(
                mission=mission,
                utc=begin,
                mode="quick" if args.quick else "full",
                python=platform.python_version(),
                sympy=sympy.__version__,
                mpmath=mpmath.__version__,
                sources=hashes,
                checks=steps,
                seconds=sum(x["seconds"] for x in steps),
                status="PASS",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
