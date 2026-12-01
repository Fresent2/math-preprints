"""Run every independent check and store its exit status, output and source hash."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    reports = []
    for script in sorted((root / "checks").glob("*.py")):
        test = subprocess.run([sys.executable, str(script)], cwd=root, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", check=False)
        reports.append({
            "script": script.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "exit_code": test.returncode,
            "stdout": test.stdout.strip(),
            "stderr": test.stderr.strip(),
        })
        print(f"{'PASS' if test.returncode == 0 else 'FAIL'} {script.name}")
    output = {"python_version": sys.version.split()[0], "all_passed": all(
        r["exit_code"] == 0 for r in reports), "checks": reports}
    (root / "verification.json").write_text(json.dumps(output, ensure_ascii=False,
                                            indent=2) + "\n", encoding="utf-8")
    return 0 if output["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

