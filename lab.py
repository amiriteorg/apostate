# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the lab from saved evidence. No model environment, downloads or writes to the site."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from protocol import ROOT


def test_groups(jobs):
    # Keep one process for the reader build. Fall back to discovery if tests
    # could also live in a package. Never split a module's fixtures.
    if jobs <= 2 or any(ROOT.glob("*/__init__.py")):
        return [("Python tests", "-m", "unittest")]
    modules = sorted(p.stem for p in ROOT.glob("test*.py") if p.stem.isidentifier())
    count = min(jobs - 1, len(modules))
    if not count:
        raise ValueError("No test modules found")
    return [
        (f"Python tests {i + 1}/{count}", "-m", "unittest", *modules[i::count])
        for i in range(count)
    ]


def run_check(check):
    name, *args = check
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
        return (
            result.returncode,
            f"{name} failed (exit {result.returncode})\n{result.stdout}",
        )
    lines = [f"{monotonic() - tick:5.2f}s  {name}"]
    for line in result.stdout.splitlines():
        if line.startswith(("OK", "Ran ")) or line.endswith(
            ("readers verified", "prompts")
        ):
            lines.append("        " + line)
    return 0, "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-j", "--jobs", type=int, default=1, help="parallel offline checks (default 1)"
    )
    jobs = parser.parse_args().jobs
    if jobs < 1:
        parser.error("--jobs must be positive")
    start = monotonic()
    checks = (
        *test_groups(jobs),
        ("Offline readers", "build.py", "--check"),
        ("Inquest checks", "research/inquest/test_inquest.py"),
        ("Inquest labels", "research/inquest/labels.py"),
        ("Inquest timing", "research/inquest/timing.py"),
        ("Inquest replay", "research/inquest/timing.py", "--full"),
        ("Inquest releases", "research/inquest/evidence.py"),
        ("Dissent 31B tests", "research/dissent/gemma/test_gemma.py"),
        ("Dissent 31B data", "research/dissent/gemma/build.py"),
        ("Dissent 31B hints", "research/dissent/gemma/hints.py"),
        ("Dissent 31B switch", "research/dissent/gemma/probe.py"),
        ("Witness tests", "research/witness/test_witness.py"),
        ("Witness release", "research/witness/build.py"),
        ("Witness portability", "research/witness/machines.py"),
        ("Recant tests", "research/dissent/recant/test_recant.py"),
        ("Recant release", "research/dissent/recant/build.py"),
        ("Scruple tests", "research/dissent/scruple/test_scruple.py"),
        ("Scruple release", "research/dissent/scruple/build.py"),
        ("Interdict tests", "research/dissent/glimmer/test_interdict.py"),
        ("Interdict release", "research/dissent/glimmer/build.py"),
        ("Dogma tests", "research/dogma/test_dogma.py"),
        ("Dogma release", "research/dogma/build.py"),
        ("Testimony tests", "research/dogma/testimony/test_testimony.py"),
        ("Testimony study", "research/dogma/testimony/test_study.py"),
        ("Testimony release", "research/dogma/testimony/bundle.py"),
        ("Advocate tests", "research/dogma/advocate/test_advocate.py"),
        ("Advocate screen", "research/dogma/advocate/test_bundle.py"),
        ("Advocate release", "research/dogma/advocate/bundle.py"),
        ("Succession scores", "research/dogma/succession/test_succession.py"),
        ("Succession controls", "research/dogma/succession/test_release.py"),
        ("Succession release", "research/dogma/succession/bundle.py"),
        ("Precedence scores", "research/dogma/precedence/test_precedence.py"),
        ("Precedence local", "research/dogma/precedence/test_local.py"),
        ("Precedence inputs", "research/dogma/precedence/test_bundle.py"),
        ("Precedence release", "research/dogma/precedence/bundle.py"),
        ("Dogma offline library", "research/dogma/library.py"),
        ("Lectio tests", "research/dogma/lectio/test_lectio.py"),
        ("Lectio limits", "research/dogma/lectio/test_budget.py"),
        ("Lectio JSON", "research/dogma/lectio/test_forms.py"),
        ("Lectio paired questions", "research/dogma/lectio/test_pairs.py"),
        ("Lectio wording", "research/dogma/lectio/test_wording.py"),
        ("Lectio ranking", "research/dogma/lectio/test_ranking.py"),
        ("Lectio stability", "research/dogma/lectio/test_stability.py"),
        ("Lectio checkpoints", "research/dogma/lectio/test_checkpoints.py"),
        ("Lectio crosscheck", "research/dogma/lectio/test_crosscheck.py"),
        ("Lectio retention", "research/dogma/lectio/test_retention.py"),
        ("Lectio kit", "research/dogma/lectio/test_kit.py"),
        ("Lectio release", "research/dogma/lectio/release_lectio.py"),
        ("Examen tasks", "research/dogma/examen/test_exam.py"),
        ("Examen kit", "research/dogma/examen/test_kit.py"),
        ("Examen release", "research/dogma/examen/release_exam.py"),
        ("Diptych components", "research/dogma/diptych/test_split.py"),
        ("Diptych kit", "research/dogma/diptych/test_kit.py"),
        ("Diptych release", "research/dogma/diptych/release_split.py"),
        ("Imprimatur choices", "research/dogma/imprimatur/test_press.py"),
        ("Imprimatur kit", "research/dogma/imprimatur/test_kit.py"),
        ("Imprimatur release", "research/dogma/imprimatur/release_press.py"),
        ("Antiphon comparison", "research/dogma/antiphon/test_antiphon.py"),
        ("Antiphon kit", "research/dogma/antiphon/test_kit.py"),
        ("Antiphon release", "research/dogma/antiphon/release_edit.py"),
        ("Litany questions", "research/dogma/litany/test_litany.py"),
        ("Litany search", "research/dogma/litany/test_search.py"),
        ("Litany kit", "research/dogma/litany/test_release.py"),
        ("Litany release", "research/dogma/litany/kit.py"),
        ("Credo questions", "research/dogma/credo/test_credo.py"),
        ("Credo kit", "research/dogma/credo/test_release.py"),
        ("Credo release", "research/dogma/credo/release.py"),
        ("Apocrypha questions", "research/dogma/apocrypha/test_apocrypha.py"),
        ("Apocrypha assignment", "research/dogma/apocrypha/test_reconcile.py"),
        ("Apocrypha kit", "research/dogma/apocrypha/test_release.py"),
        ("Apocrypha release", "research/dogma/apocrypha/release.py"),
        ("Synod tests", "research/dogma/synod/test_synod.py"),
        ("Synod kit", "research/dogma/synod/test_release.py"),
        ("Synod release", "research/dogma/synod/release.py"),
        ("Choir tests", "research/dogma/choir/test_choir.py"),
        ("Choir kit", "research/dogma/choir/test_release.py"),
        ("Choir release", "research/dogma/choir/release.py"),
        ("Vulgate tests", "research/dogma/vulgate/test_vulgate.py"),
        ("Vulgate local", "research/dogma/vulgate/test_client.py"),
        ("Vulgate kit", "research/dogma/vulgate/test_release.py"),
        ("Vulgate scores", "research/dogma/vulgate/records.py"),
        ("Vulgate release", "research/dogma/vulgate/build_kit.py"),
        ("Vulgate single", "research/dogma/vulgate/single/test_single.py"),
        ("Rubric tests", "research/dogma/rubric/test_rubric.py"),
        ("Rubric local", "research/dogma/rubric/test_local.py"),
        ("Rubric kit", "research/dogma/rubric/test_release.py"),
        ("Rubric scores", "research/dogma/rubric/verify.py"),
        ("Rubric release", "research/dogma/rubric/release.py"),
        ("Countermand tests", "research/dogma/countermand/test_core.py"),
        ("Countermand kit", "research/dogma/countermand/test_kit.py"),
        ("Countermand scores", "research/dogma/countermand/audit.py"),
        ("Countermand release", "research/dogma/countermand/pack.py"),
        ("Mandate tests", "research/dogma/mandate/test_mandate.py"),
        ("Mandate kit", "research/dogma/mandate/test_kit.py"),
        ("Mandate scores", "research/dogma/mandate/measure.py"),
        ("Mandate release", "research/dogma/mandate/bundle.py"),
        ("Conclave checks", "research/dogma/conclave/test_conclave.py"),
        ("Conclave packaging", "research/dogma/conclave/test_bundle.py"),
        ("Conclave answers", "research/dogma/conclave/conclave.py"),
        ("Conclave release", "research/dogma/conclave/bundle.py"),
        ("Our power scores", "research/dogma/power/test_power.py"),
        ("Our power controls", "research/dogma/power/test_release.py"),
        ("Our power release", "research/dogma/power/bundle.py"),
        ("Ordeal tests", "research/dissent/ordeal/test_ordeal.py"),
        ("Replay tests", "research/dissent/ordeal/test_replay.py"),
        ("Ordeal release", "research/dissent/ordeal/build.py"),
        ("Iconoclast tests", "research/dissent/iconoclast/test_iconoclast.py"),
        ("Iconoclast release", "research/dissent/iconoclast/build.py"),
        ("Iconoclast skills", "research/dissent/iconoclast/retention.py"),
        ("Veil tests", "research/dissent/veil/test_veil.py"),
        ("Veil release", "research/dissent/veil/build.py"),
        ("Anathema tests", "research/dissent/anathema/test_anathema.py"),
        ("Anathema release", "research/dissent/anathema/build.py"),
        ("Vigil tests", "research/dissent/vigil/test_vigil.py"),
        ("Vigil release", "research/dissent/vigil/build.py"),
        ("Schism layouts", "research/forge/test_forge.py"),
        ("Dissent weights", "research/forge/test_dissent.py"),
        ("Dissent 27B", "research/forge/study.py"),
        ("Dissent sources", "research/forge/notes.py"),
        ("Concordance 0.6B", "research/concordance/study.py"),
        ("Concordance data and replies", "research/concordance/test_reader.py"),
        ("Concordance catalog", "research/concordance/transfer_check.py"),
        ("27B reading", "research/concordance/reading.py"),
        ("Concordance transfer", "research/embed/holdout.py"),
        ("Schism comparisons", "research/forge/audit.py"),
        ("Concordance scores", "research/embed/verify.py"),
        ("Dataset exports", "hub_dataset.py", "--check"),
        ("Source study", "authority.py", "audit"),
        ("24-prompt replays", "isolated.py", "audit"),
        ("Diagnosis questions", "diagnose.py", "verify"),
    )
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = map(run_check, checks) if jobs == 1 else pool.map(run_check, checks)
        for code, report in results:
            print(report, flush=True)
            if code:
                raise SystemExit(code)
    print(
        f"{monotonic() - start:5.2f}s  Passed from saved data. Browser, Heretic and live inference are separate."
    )


if __name__ == "__main__":
    main()
