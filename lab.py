# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the lab from saved evidence. No model environment, downloads or writes to the site."""

import subprocess
import sys
from time import monotonic

from protocol import ROOT


def main():
    start = monotonic()
    checks = (
        ("Python tests", "-m", "unittest"),
        ("Dissent 27B", "research/forge/study.py"),
        ("Dissent sources", "research/forge/notes.py"),
        ("Concordance 0.6B", "research/concordance/study.py"),
        ("Concordance data and replies", "research/concordance/test_reader.py"),
        ("Concordance catalog", "research/concordance/transfer_check.py"),
        ("27B reading", "research/concordance/reading.py"),
        ("Concordance transfer", "research/embed/holdout.py"),
        ("Schism comparisons", "research/forge/audit.py"),
        ("Concordance scores", "research/embed/verify.py"),
        ("Offline readers", "build.py", "--check"),
        ("Dataset exports", "hub_dataset.py", "--check"),
        ("Source study", "authority.py", "audit"),
        ("24-prompt replays", "isolated.py", "audit"),
        ("Diagnosis questions", "diagnose.py", "verify"),
    )
    for name, *args in checks:
        tick = monotonic()
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-X", "utf8", *args],
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
        )
        if result.returncode:
            print(result.stdout)
            raise SystemExit(result.returncode)
        print(f"{monotonic() - tick:5.2f}s  {name}", flush=True)
        for line in result.stdout.splitlines():
            if line.startswith(("OK", "Ran ")) or line.endswith(
                ("readers verified", "prompts")
            ):
                print("        " + line)
    print(
        f"{monotonic() - start:5.2f}s  Passed from saved data. Browser, Heretic and live inference are separate."
    )


if __name__ == "__main__":
    main()
