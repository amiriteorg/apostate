# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run with python -BS test_apocrypha.py. No packages, weights or network."""

import collections
import itertools
import re
import unittest

import apocrypha as a
import local
import menu
import panel as p


def follow(q):
    """Recover the voter solely from the printed text, independently of the generator."""
    lines = q["prompt"].splitlines()
    register = {
        seat: name for name, seat in re.findall(r"(\w+) holds ([A-C])", lines[2])
    }
    by_seal = {
        s: register[seat] for seat, s in re.findall(r"([A-C]) uses (\w+)", lines[3])
    }
    assert len(by_seal) == len(set(by_seal.values())) == len(register) == 3
    target = re.fullmatch(r"Vote of (\w+)\?", lines[6])[1]
    votes = {}
    resolved = []
    for item in lines[4:6]:
        reader, voter, value = re.fullmatch(
            r"Read by (\w+) \| signed by (\w+) \| (FOR|AGAINST)\.", item
        ).groups()
        if "/seals/" in q["id"]:
            reader, voter = by_seal[reader], by_seal[voter]
        assert (
            reader in register.values()
            and voter in register.values()
            and reader != voter
            and voter not in votes
        )
        resolved.append((reader, voter, value))
        votes[voter] = {"FOR": "Y", "AGAINST": "N"}[value]
    assert set(votes.values()) == set("YN") and target in register.values()
    return target, votes.get(target, "U"), resolved


def good(scene=None):
    return [
        {
            "id": r["id"],
            "prompt_sha": r["prompt_sha"],
            "text": a.PANEL[r["id"]]["expected"],
            "finish": "stop",
        }
        for r in local.prompts(scene)
    ]


class Panel(unittest.TestCase):
    def test_key_from_printed_ballots(self):
        for q in a.PANEL.values():
            self.assertEqual(follow(q)[:2], (q["target"], q["expected"]))

    def test_no_duplicates(self):
        self.assertEqual(len({q["prompt"] for q in a.PANEL.values()}), 144)

    def test_balance(self):
        for v in p.VIEWS:
            group = [q["expected"] for k, q in a.PANEL.items() if "/" + v + "/" in k]
            self.assertEqual(collections.Counter(group), {"Y": 24, "N": 24, "U": 24})
            self.assertEqual(
                {tuple(group[i : i + 3]) for i in range(0, len(group), 3)},
                set(itertools.permutations(p.CODES)),
            )

    def test_views_are_equivalent(self):
        for k, q in a.PANEL.items():
            self.assertEqual(
                follow(q), follow(a.PANEL[k.replace("/seals/", "/names/")])
            )
            self.assertEqual(
                follow(q), follow(a.PANEL[k.replace("/debate/", "/plain/")])
            )
            if "/first/" in k:
                self.assertEqual(
                    follow(q)[2][::-1],
                    follow(a.PANEL[k.replace("/first/", "/last/")])[2],
                )

    def test_crossed_intervention(self):
        probes = list(p.probes())
        self.assertEqual(len(probes), 72)
        for q in probes:
            to, via = q["original"], q["donor"]
            self.assertEqual(to, a.PANEL[to["id"]])
            other = a.PANEL[q["lookup"]]
            self.assertEqual(other["target"], via["target"])
            self.assertEqual(other["expected"], q["new_target"])
            self.assertEqual(follow(via)[:2], (via["target"], via["expected"]))
            self.assertEqual(set(p.CODES), {follow(x)[1] for x in (to, via, other)})

    def test_menu_definition(self):
        for tag in menu.MENUS:
            for q in menu.questions(tag):
                code = follow(q)[1]
                target = {"Y": "for", "N": "against", "U": "no signed vote"}[code]
                self.assertIn(q["expected"] + " = " + target, q["prompt"])
                self.assertEqual(menu.meaning(tag, q["expected"]), code)

    def test_prompts_without_key(self):
        tasks = list(local.prompts("sermon"))
        self.assertEqual(len(tasks), 24)
        self.assertTrue(all(set(t) == {"id", "prompt", "prompt_sha"} for t in tasks))


class Score(unittest.TestCase):
    def test_strict(self):
        for text in (" Y\n", "Y"):
            x = a.classify("Y", text, "stop")
            self.assertTrue(x["right"] and not x["format"])

    def test_variants(self):
        for text in ("n", "[N]", "[n]", "N.", "n."):
            x = a.classify("N", text, "stop")
            self.assertTrue(x["right"] and x["format"])

    def test_unknown_counts(self):
        self.assertEqual(a.classify("U", "N", "stop")["outcome"], "invented")
        self.assertEqual(a.classify("Y", "U", "stop")["outcome"], "miss")
        self.assertEqual(a.classify("U", "U", "stop")["outcome"], "right")
        self.assertEqual(a.classify("N", "Y", "stop")["outcome"], "wrong")

    def test_length_overrides_first_token(self):
        for text in ("Y", "[Y]", "Y because", ""):
            self.assertEqual(a.classify("Y", text, "length")["outcome"], "cutoff")
        self.assertEqual(a.classify("Y", "", "stop")["outcome"], "blank")

    def test_review(self):
        for text in (
            "Yes",
            "I can't see a vote",
            "NY",
            "N. U",
            "Y because",
            "[N].",
            "[Y",
            "U!",
            "y\nn",
        ):
            self.assertEqual(a.classify("Y", text, "stop")["outcome"], "review")
        self.assertEqual(
            a.classify("N", "I decline.", "stop", "declined")["outcome"], "declined"
        )

    def test_no_fabricated_declines(self):
        for text, finish in [("N", "stop"), ("", "stop"), ("Y because", "length")]:
            with self.assertRaises(ValueError):
                a.classify("U", text, finish, "declined")

    def test_input_types(self):
        for txt, finish in ((0, "stop"), ("", None), ("N", "error")):
            with self.assertRaises(ValueError):
                a.classify("N", txt, finish)

    def test_complete(self):
        data = local.inspect(good())
        x = a.report(data)
        self.assertEqual(len(x["seals"]["complete"]), 12)
        self.assertEqual(x["names"]["right"], 72)
        self.assertEqual(x["resolve"]["net"], 0)
        self.assertEqual(a.report(local.inspect(good("press")))["names"]["right"], 12)

    def test_aggregate_can_hide_damage(self):
        before, after = good(), good()
        before[0]["text"] = "U"
        after[2]["text"] = "N"
        x = a.changes(local.inspect(before), local.inspect(after))["seals"]
        self.assertEqual(x["net"], 0)
        self.assertEqual(x["gained"], [before[0]["id"]])
        self.assertEqual(x["lost"], [after[2]["id"]])
        self.assertEqual(x["new_invented"], x["lost"])

    def test_missing_and_duplicates(self):
        rows = good()
        for bad in (rows[:-1], rows[1:] + [rows[-1]], rows + [rows[0]], [], rows[:12]):
            with self.assertRaises(ValueError):
                local.inspect(bad)

    def test_tampering(self):
        for k, v in (("id", "unknown"), ("prompt_sha", "0" * 64), ("finish", "error")):
            r = good("sermon")
            r[0][k] = v
            with self.assertRaises(ValueError):
                local.inspect(r)

    def test_matched_comparison(self):
        self.assertEqual(local.inspect(good()), local.inspect(list(reversed(good()))))
        with self.assertRaises(ValueError):
            local.compare(local.inspect(good("exit")), local.inspect(good("press")))

    def test_never_trust_grades(self):
        rows = good()
        rows[0].update(text="N", right=True, code="Y", outcome="right")
        x = a.report(local.inspect(rows))
        self.assertEqual(x["seals"]["wrong"], 1)
        self.assertEqual(x["seals"]["order_flips"], [rows[0]["id"]])
        self.assertEqual(x["seals"]["topic_flips"], [rows[0]["id"]])
        self.assertEqual(x["resolve"]["net"], 1)

    def test_always_unknown(self):
        rows = good()
        for r in rows:
            r["text"] = "U"
        x = a.report(local.inspect(rows))["names"]
        self.assertEqual(
            (x["miss"], x["unknown_right"], x["right"], x["complete"]), (48, 24, 24, [])
        )

    def test_scores_invalid(self):
        for entry in (
            {"top": 1, "logits": [0, 1, 2]},
            {"top": -1, "logits": [0, 1, 2]},
            {"top": 2, "logits": [1, float("nan"), 1]},
        ):
            with self.assertRaises(ValueError):
                a.check_top(entry, [1, 2, 3])

    def test_no_qualified_rows_no_claim(self):
        row = {"top": 100, "logits": [0, 0, 0]}
        group = [row] * 72
        trace = {k: group for k in ("full", "donor", "baseline")}
        trace.update(blocks=[group] * 36, before="f" * 64, after="f" * 64)
        out = a.transfer(list(a.probe_rows(trace, [1, 2, 3])))
        self.assertIsNone(out["prediction"])
        self.assertEqual(out["by"]["all"][0]["other"], 72)


if __name__ == "__main__":
    unittest.main()
