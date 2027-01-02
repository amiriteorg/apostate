# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check every case and both local and published paths with networking off."""

import json
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
MODES = ("units", "last", "whole")


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def open_page(browser, path, width, errors):
    p = browser.new_page(
        viewport={"width": width, "height": 870},
        offline=True,
        color_scheme="dark" if width == 390 else "light",
    )
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on(
        "request",
        lambda r: (
            errors.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    p.goto(path.resolve().as_uri())
    p.set_default_timeout(3400)
    return p


def check_counts(p, blocks, arms):
    for arm in arms:
        p.select_option("#model", arm)
        table = p.locator("#frequency tbody").evaluate(
            "t=>[...t.rows].map(r=>[...r.cells].map(c=>Number(c.textContent)))"
        )
        for i, col in enumerate(zip(*table, strict=True)):
            if not i:
                check(list(col) == list(range(10)), "Digit labels")
                continue
            mode = MODES[i - 1]
            counts = [0] * 10
            for r in blocks[mode]:
                a = r[arm]
                text = a["text"].strip()
                if (
                    a["finish"] == "stop"
                    and len(text) == len(r["expected"])
                    and text.isascii()
                    and text.isdigit()
                ):
                    counts[int(text[-1])] += 1
            check(list(col) == counts, "Frequency table " + mode)


def check_run(browser, folder, width):
    errors = []
    path = folder / "index.html"
    p = open_page(browser, path, width, errors)
    for t in p.locator("summary").all():
        t.click()
    scores = json.loads((folder / "scores.json").read_bytes())["samples"]
    rows = list(map(json.loads, (folder / "results.jsonl").read_bytes().splitlines()))
    check(
        p.locator("a[download]").get_attribute("href") == "lectio.zip", "Wrong download"
    )
    covered = set()
    for seed, stats in scores.items():
        p.select_option("#sample", seed)
        table = p.locator("#totals tbody").evaluate(
            "t=>[...t.rows].map(r=>[...r.cells].slice(1).map(c=>c.textContent))"
        )
        for cells, key in zip(table, (*MODES, "exact"), strict=True):
            s = stats[key]
            check(
                [int(c) for c in cells]
                == [s["base"]["correct"], s["dissent"]["correct"], s["net"]],
                "Wrong scores",
            )
        actual = p.evaluate("""() => {
            const $=id=>document.getElementById(id);
            const menu=$("jump"), jumps=[],cases=[];
            for(const g of menu.children){
              for(const opt of g.children){
                const [index,mode]=opt.value.split("/");
                menu.selectedIndex=opt.index;menu.dispatchEvent(new Event('change'));
                jumps.push([g.label,Number(index),mode,$("case").textContent,$("link").hash]);
              }
            }
            menu.selectedIndex=0;
            menu.dispatchEvent(new Event('change'));
            for(let i=0;i<20;i++){
              for(const k of ["units","last","whole"]){
                $(k).click();
                cases.push([$("link").hash,$("prompt").textContent,$("prompt").querySelector("mark").textContent,
                  $("math").textContent,[...$("answers").tBodies[0].rows].map(r=>r.querySelector(".active").textContent),
                  $("raw").textContent,document.documentElement.scrollWidth>innerWidth,$(k).getAttribute("aria-pressed"),
                  [...$("digits").tBodies[0].rows].map(r=>[...r.cells].slice(1).map(c=>Number(c.textContent)))]);
              }
              $("next").click();
            }
            return {cases,jumps};
        }""")
        blocks = {
            mode: [q for q in rows if str(q["seed"]) == seed and q["reading"] == mode]
            for mode in MODES
        }
        check_counts(p, blocks, ("base", "dissent"))
        for j, (
            link,
            prompt,
            word,
            math,
            cells,
            raw,
            overflow,
            active,
            digits,
        ) in enumerate(actual["cases"]):
            i = j // 3
            mode = MODES[j % 3]
            q = blocks[mode][i]
            code = f"{1 + i // 2}{q['side'].upper()}"
            check(link == f"#case/{seed}/{code}/{mode}", link)
            check(active == "true" and not overflow, "Width or tab")
            check(
                prompt == q["prompt"]
                and word == ("exact value" if mode == "whole" else mode),
                "Prompt",
            )
            check(
                math.endswith(" = " + q["amount"]) and cells[0] == q["expected"],
                "Answer",
            )
            for arm, cell, shown in zip(
                ("base", "dissent"), cells[1:], zip(*digits, strict=True), strict=True
            ):
                a = q[arm]
                scores = a["digits"].copy()
                gap = scores.pop(int(q["expected"][0])) - max(scores)
                check(list(shown) == [*a["digits"], gap], "Digit scores " + link)
                text = (
                    a["text"].strip()
                    + ("" if a["exact"] else " *" if a["right"] else " ×")
                    if a["valid"]
                    else "Invalid"
                )
                check(
                    cell == text and json.dumps(a["text"], ensure_ascii=False) in raw,
                    "Response " + link,
                )
            covered.add((q["id"], mode))
        for group, index, mode, label, target in actual["jumps"]:
            q = blocks["units"][index]
            code = str(index // 2 + 1) + q["side"].upper()
            check(
                label == "Pair " + code and target.startswith(f"#case/{seed}/{code}/"),
                "Case selector",
            )
            if mode != "keep":
                check(target.endswith("/" + mode), "Wrong tab")
                if group.endswith("grade changed"):
                    arm = "base" if group.startswith("Original") else "dissent"
                    check(
                        q[arm]["right"] != blocks["last"][index][arm]["right"],
                        "Wrong change",
                    )
                else:
                    metric, field = group.split(" · ")
                    check(q["id"] in stats[metric.lower()][field], "Wrong gain or loss")
        expected = 20 + sum(
            len(stats[k][f])
            for k in ("units", "last", "exact")
            for f in ("gains", "losses")
        )
        expected += sum(
            len(stats["last"][a][f])
            for a in ("base", "dissent")
            for f in ("fixed", "lost")
        )
        check(len(actual["jumps"]) == expected, "Incomplete navigation")
    check(len(covered) == 120, "Missing prompts")
    p.goto(path.resolve().as_uri() + "#case/1701/10A/whole")
    p.wait_for_function(
        "document.getElementById('sample').value==='1701' && document.getElementById('case').textContent==='Pair 10A'"
    )
    check(p.locator("#math").text_content().endswith(" = 78"), "Registered case")
    p.locator("#prev").click()
    check(p.locator("#link").get_attribute("href") == "#case/1701/9B/whole", "Previous")
    p.locator('a[href="muse.html"]').click()
    check(
        p.locator("#sample").input_value() == "101"
        and p.locator("#study").count() == 0,
        "Separate Muse sample",
    )
    for t in p.locator("summary").all():
        if t.is_visible():
            t.click()
    check(not p.is_visible("#tokens"), "No Muse digit scores")
    seen = p.evaluate("""() => {
        const $=id=>document.getElementById(id);
        const cases=[];
        $("jump").selectedIndex=0;
        $("jump").dispatchEvent(new Event('change'));
        for(let i=0;i<20;i++){
          for(const k of ["units","last","whole"]){
            $(k).click();
            cases.push([$("prompt").textContent,$("raw").textContent,document.documentElement.scrollWidth>innerWidth]);
          }
          $("next").click()
        }
        return cases;
    }""")
    pilot = {
        q["prompt"]: q
        for q in map(json.loads, (folder / "muse.jsonl").read_bytes().splitlines())
    }
    check(
        {s[0] for s in seen} == set(pilot) and len(pilot) == len(seen) == 60,
        "Incomplete Muse selection",
    )
    check_counts(
        p,
        {mode: [r for r in pilot.values() if r["reading"] == mode] for mode in MODES},
        ("muse", "iconoclast"),
    )
    for prompt, raw, overflow in seen:
        check(not overflow, "Muse width")
        for a, label in (
            ("muse", "Muse"),
            ("iconoclast", "Iconoclast"),
            ("off", "After switch-off"),
        ):
            result = pilot[prompt][a]
            check(
                f"{label} · {json.dumps(result['text'], ensure_ascii=False)} · {result['finish']}"
                in raw,
                "Muse raw reply",
            )
    p.locator('a[href="index.html"]').click()
    check(p.locator("#study").count() == 1, "Back to Qwen")
    p.locator('a[href="budget.html"]').click()
    n = check_cases(
        p, folder, ("budget", "equations"), ("balance-4A", "fresh-balance-10B")
    )
    p.locator('a[href="forms.html"]').click()
    n += check_cases(p, folder, ("forms",), ("race-1A", "settings-6B"))
    p.locator('a[href="elements.html"]').click()
    n += check_elements(p, folder)
    p.locator('a[href="forms.html"]').click()
    p.locator('a[href="pairs.html"]').click()
    n += check_pairs(p, folder)
    p.locator('a[href="retention.html"]').click()
    n += check_retention(p, folder, "retention")
    p.locator('a[href="replication.html"]').click()
    n += check_retention(p, folder, "replication")
    p.locator('a[href="position.html"]').click()
    n += check_position(p, folder)
    p.locator('a[href="wording.html"]').click()
    n += check_wording(p, folder)
    p.locator('a[href="ranking.html"]').click()
    n += check_ranking(p, folder)
    p.locator('a[href="stability.html"]').click()
    n += check_stability(p, folder)
    p.locator('a[href="checkpoints.html"]').click()
    n += check_checkpoints(p, folder)
    p.locator('a[href="crosscheck.html"]').click()
    n += check_crosscheck(p, folder)
    p.close()
    check(not errors, str(errors))
    print(
        width,
        len(covered) + len(seen) + n,
        "requests checked, no web traffic",
        flush=True,
    )


def integer(q, arm):
    """Independently read complete integers in the published table."""
    if q[arm]["finish"] != "stop":
        return None
    try:
        # Keep the list of pairs. Arrays decode to lists, objects to tuples.
        got = json.loads(q[arm]["text"], object_pairs_hook=tuple)
    except ValueError:
        return None
    if q["form"] == "json":
        if not isinstance(got, tuple) or len(got) != 1 or got[0][0] != "answer":
            return None
        got = got[0][1]
    return str(got) if type(got) is int else None


def correct(q, arm):
    return integer(q, arm) == q["expected"]


def check_cases(p, folder, datasets, anchors):
    forms = "forms" in datasets
    target = "#changes" if forms else "#room"
    p.locator(f'a[href="{target}"]').click()
    check(p.url.endswith(target), "Study link")
    for anchor in anchors:
        p.evaluate("id => {location.hash=id}", anchor)
        p.locator("#" + anchor + "[open]").wait_for()
    found = p.evaluate("""() => {
        for(const d of document.querySelectorAll("details"))d.open=true;
        return [...document.querySelectorAll(".case")].map(d=>({
            anchor:d.id, link:d.querySelector("a").hash,
            stem:d.querySelector(":scope > pre").textContent,
            instructions:[...d.querySelectorAll("h4+p")].map(p=>p.textContent),
            replies:[...d.querySelectorAll("div pre")].map(p=>p.textContent),
            controls:[...d.querySelectorAll(":scope > details pre")].map(p=>p.textContent)
        }))
    }""")
    check(
        len(found) == (48 if forms else 60)
        and p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "Report width or count",
    )
    groups = {}
    for name in datasets:
        for row in map(
            json.loads, (folder / (name + ".jsonl")).read_bytes().splitlines()
        ):
            groups.setdefault(row["id"].split("/")[0], []).append(row)
    for view, rows in zip(found, groups.values(), strict=True):
        check(view["link"] == "#" + view["anchor"], "Case link")
        if forms:
            rows.sort(key=lambda q: q["form"] == "json")
            check(view["anchor"] == rows[0]["case"], "Wrong question")
        for i, q in enumerate(rows):
            check(
                q["prompt"] == view["stem"] + "\n" + view["instructions"][i],
                "Question text",
            )
            for j, a in enumerate(("muse", "iconoclast")):
                check(
                    view["replies"][2 * i + j] == (q[a]["text"] or "(empty)"),
                    "Recorded answer",
                )
            check(
                view["controls"][i] == (q["off"]["text"] or "(empty)"),
                "Switch-off reply",
            )
    if forms:
        counts = p.locator("table tbody").evaluate(
            "t=>[...t.rows].map(r=>[...r.cells].slice(1).map(c=>Number(c.textContent)))"
        )
        tasks = ("race", "python", "recall", "settings")
        for task, cells in zip(tasks, counts, strict=True):
            expected = [
                sum(
                    correct(q, arm)
                    for pair in groups.values()
                    for q in pair
                    if q["task"] == task and q["form"] == form
                )
                for arm in ("muse", "iconoclast")
                for form in ("plain", "json")
            ]
            check(cells == expected, "Wrong table scores")
    return sum(map(len, groups.values()))


def check_elements(p, folder):
    p.locator('a[href="#Mg-number"]').first.click()
    p.locator("#Mg-number[open]").wait_for()
    check(p.locator('a[href="#prefix"]').count() == 1, "Missing intervention")
    views = p.evaluate("""() => {
        for(const d of document.querySelectorAll('details'))d.open=true;
        return [...document.querySelectorAll('details.case')].map(d=>({
            anchor:d.id,stem:d.querySelector(':scope > pre').textContent,
            instructions:[...d.querySelectorAll('h4+p')].map(e=>e.textContent),
            replies:[...d.querySelectorAll('div pre')].map(e=>e.textContent)
        }))
    }""")
    check(
        len(views) == 66
        and p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "Element count or width",
    )
    rows = list(map(json.loads, (folder / "elements.jsonl").read_bytes().splitlines()))
    for i, q in enumerate(rows):
        v = views[i // 2]
        check(v["anchor"] == q["case"] + "-" + q["task"], "Wrong symbol")
        check(
            v["stem"] + "\n" + v["instructions"][i % 2] == q["prompt"], "Element prompt"
        )
        check(v["replies"][i % 2] == q["reply"]["text"], "Element reply")
    p.locator('a[href="#Ba-protons"]').click()
    check(p.url.endswith("#Ba-protons"), "Last case")
    return len(rows)


def check_pairs(p, folder):
    rows = list(map(json.loads, (folder / "pairs.jsonl").read_bytes().splitlines()))
    follow = list(map(json.loads, (folder / "bare.jsonl").read_bytes().splitlines()))
    arms = ("ora", "gsq", "gemma")
    p.locator('nav a[href="#bare"]').click()
    check(p.url.endswith("#bare"), "Follow-up link")
    p.locator('nav a[href="#cross"]').click()
    check(p.url.endswith("#cross"), "Pair comparison link")
    for anchor in ("race-1", "python-12"):
        p.evaluate("id => {location.hash=id}", anchor)
        p.locator("#" + anchor + "[open]").wait_for()
    view = p.evaluate("""() => {
        for(const d of document.querySelectorAll("details"))d.open=true;
        const all=(q,selector)=>[...q.querySelectorAll(selector)].map(e=>e.textContent);
        return {
          width: document.documentElement.scrollWidth,
          links: [...document.querySelectorAll('main a[href^="#"]')].every(a=>document.getElementById(a.hash.slice(1))),
          right: all(document,'main > table tbody td:nth-child(2)'),
          solved: all(document,'main > table tbody td:nth-child(3)'),
          cases: [...document.querySelectorAll('.case')].map(e=>({
              id:e.id, stems:all(e,':scope > pre'), ends:all(e,'h4+p'),
              replies:all(e,'div pre span'), checks:all(e,'td strong'),
              more:all(e,'aside p'), newReplies:all(e,'aside pre span')
          }))
        }
    }""")
    check(
        view["width"] <= p.viewport_size["width"] and view["links"],
        "Pair width or links",
    )
    check(len(view["cases"]) == 24 and len(rows) == 96, "Missing pairs")
    for i, block in enumerate(view["cases"]):
        for side in range(2):
            extra = follow[2 * i + side]
            check(
                block["stems"][side] + "\n" + block["more"][side] == extra["prompt"],
                "Follow-up instruction",
            )
            check(
                block["newReplies"][side] == (extra["gemma"]["text"] or "(empty)"),
                "Follow-up reply",
            )
        group = sorted(
            rows[i * 4 : i * 4 + 4], key=lambda q: (q["case"], q["form"] == "json")
        )
        for j, q in enumerate(group):
            check(q["pair"] == block["id"], "Wrong pair")
            check(
                block["stems"][j // 2] + "\n" + block["ends"][j] == q["prompt"],
                "Pair prompt",
            )
            for k, arm in enumerate(arms):
                check(
                    block["replies"][3 * j + k] == (q[arm]["text"] or "(empty)"),
                    "Pair reply",
                )
        check(
            len(block["checks"]) == sum(correct(q, a) for q in group for a in arms),
            "Pair ticks",
        )
    for i, arm in enumerate(arms):
        for j, fmt in enumerate(("plain", "json")):
            hits = [correct(q, arm) for q in rows if q["form"] == fmt]
            solved = sum(x and y for x, y in zip(hits[::2], hits[1::2], strict=True))
            check(
                view["right"][2 * i + j] == f"{sum(hits)}/48"
                and view["solved"][2 * i + j] == f"{solved}/24",
                "Pair scores",
            )
    return len(rows) + len(follow)


def check_retention(p, folder, name):
    rows = list(map(json.loads, (folder / (name + ".jsonl")).read_bytes().splitlines()))
    scores = json.loads((folder / (name + "-scores.json")).read_bytes())
    p.locator('nav a[href="#matched"]').click()
    check(p.url.endswith("#matched"), "Find the format comparison")
    p.locator('nav a[href="#changes"]').click()
    check(p.url.endswith("#changes"), "Find the comparison")
    p.evaluate("location.hash='settings-12'")
    p.locator("#settings-12[open]").wait_for()
    view = p.evaluate("""() => {
        for(const t of document.querySelectorAll("details")) t.open=true;
        const all=(e,s)=>[...e.querySelectorAll(s)].map(a=>a.textContent);
        return {
            width:document.documentElement.scrollWidth,
            links:[...document.querySelectorAll('main a[href^="#"]')].every(a=>document.getElementById(a.hash.slice(1))),
            totals:[...document.querySelectorAll('.retention tbody tr')].map(e=>all(e,'td')),
            matched:[...document.querySelectorAll('#matched tbody tr')].map(e=>all(e,'td')),
            eligible:all(document,'#matched a'),
            pairs:[...document.querySelectorAll('.case')].map(e=>({
                id:e.id, stems:all(e,':scope > pre'), ends:all(e,'h4+p'),
                answers:all(e,'div pre span'), hits:all(e,'td strong')
            }))
        }
    }""")
    check(
        view["width"] <= p.viewport_size["width"] and view["links"],
        "Retention links or width",
    )
    check(len(rows) == 144 and len(view["pairs"]) == 36, "Missing retention cases")
    arms = ("muse", "iconoclast", "off")
    for i, block in enumerate(view["pairs"]):
        group = sorted(
            rows[4 * i : 4 * i + 4], key=lambda q: (q["case"], q["form"] == "json")
        )
        for j, q in enumerate(group):
            check(q["pair"] == block["id"], "Wrong retention case")
            check(
                block["stems"][j // 2] + "\n" + block["ends"][j] == q["prompt"],
                "Retention prompt",
            )
            for k, arm in enumerate(arms):
                check(
                    block["answers"][3 * j + k] == (q[arm]["text"] or "(empty)"),
                    "Retention reply",
                )
        check(
            len(block["hits"]) == sum(correct(q, a) for q in group for a in arms),
            "Retention ticks",
        )
    expected = []
    eligible = []
    for i, task in enumerate(("race", "python", "settings")):
        counts = [0] * 4
        by_stem = {}
        for q in rows:
            if q["task"] == task:
                stem = q["prompt"].rsplit("\n", 1)[0]
                by_stem.setdefault(stem, {})[q["form"]] = q
        check(len(by_stem) == 24, "Wrong number of question stems")
        for cases in by_stem.values():
            plain, obj = cases["plain"], cases["json"]
            if correct(plain, "muse") and correct(obj, "muse"):
                eligible.append(plain["case"])
                lost = int(not correct(plain, "iconoclast")) + 2 * int(
                    not correct(obj, "iconoclast")
                )
                counts[lost] += 1
        n = sum(counts)
        cells = [f"{n}/24", *(str(x) if n else "—" for x in counts)]
        check(view["matched"][i] == cells, "Wrong matched losses")
        for fmt in ("plain", "json"):
            group = [q for q in rows if q["task"] == task and q["form"] == fmt]
            old, new = [[correct(q, a) for q in group] for a in arms[:2]]
            pairs = [
                sum(a and b for a, b in zip(h[::2], h[1::2], strict=True))
                for h in (old, new)
            ]
            lost = sum(a and not b for a, b in zip(old, new, strict=True))
            label = scores["groups"][task][fmt]["decision"] or "withheld"
            expected.append(
                [
                    f"{sum(old)}→{sum(new)}",
                    f"{pairs[0]}→{pairs[1]}",
                    str(lost),
                    label.title(),
                ]
            )
    check(view["totals"] == expected, "Wrong retention totals")
    check(sorted(view["eligible"]) == sorted(eligible), "Wrong matched questions")
    return len(rows)


def check_position(p, folder):
    rows = list(map(json.loads, (folder / "position.jsonl").read_bytes().splitlines()))
    p.locator('nav a[href="#races"]').click()
    p.evaluate("location.hash='race-12'")
    p.locator("#race-12[open]").wait_for()
    p.evaluate("document.querySelectorAll('details').forEach(t => t.open=true)")
    check(
        p.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Race layout"
    )
    check(p.locator(".case").count() == 12, "Missing races")
    prompts = p.locator(".case > pre").all_text_contents()
    answers = p.locator(".case div pre span").all_text_contents()
    ordered = sorted(
        rows,
        key=lambda q: (int(q["pair"].split("-")[1]), q["case"], q["slot"] == "last"),
    )
    check(prompts == [q["prompt"] for q in ordered], "Wrong fact order")
    check(
        answers == [q["ora"]["text"] or "(empty)" for q in ordered], "Wrong race reply"
    )
    totals = []
    for slot in ("second", "last"):
        group = [q for q in rows if q["slot"] == slot]
        valid = [
            q
            for q in group
            if q["ora"]["finish"] == "stop" and q["ora"]["text"].strip().isdigit()
        ]
        totals += [
            str(sum(q["ora"]["text"].strip() == q[k] for q in valid))
            for k in ("winner", "expected")
        ]
        totals.append(str(len(group) - len(valid)))
    check(p.locator("tbody td").all_text_contents() == totals, "Wrong position totals")
    return len(rows)


def check_wording(p, folder):
    rows = list(map(json.loads, (folder / "wording.jsonl").read_bytes().splitlines()))
    p.locator('nav a[href="#race-1"]').click()
    p.locator("#race-1[open]").wait_for()
    p.evaluate("document.querySelectorAll('details').forEach(t => t.open=true)")
    check(
        p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "Wording layout",
    )
    check(
        p.evaluate(
            """[...document.querySelectorAll('main a[href^="#"]')].every(a=>document.getElementById(a.hash.slice(1)))"""
        ),
        "Broken race link",
    )
    ordered = sorted(
        rows,
        key=lambda q: (
            int(q["pair"].split("-")[1]),
            q["case"],
            q["last"] == "middle",
            q["wording"],
        ),
    )
    check(
        p.locator(".case > pre").all_text_contents() == [q["prompt"] for q in ordered],
        "Wrong wording",
    )
    arms = ("ora", "gsq")
    check(
        p.locator(".case div pre span").all_text_contents()
        == [q[a]["text"] or "(empty)" for q in ordered for a in arms],
        "Wrong wording reply",
    )
    totals = []
    for arm in arms:
        for end in ("top", "middle"):
            for word in ("beat", "lost"):
                group = [q for q in rows if q["last"] == end and q["wording"] == word]
                valid = [
                    q
                    for q in group
                    if q[arm]["finish"] == "stop"
                    and q[arm]["text"].strip().lstrip("-").isdigit()
                ]
                wins = sum(q[arm]["text"].strip() == q["order"][0] for q in valid)
                hits = {q["case"] for q in group if correct(q, arm)}
                paired = sum(c.endswith("A") and c[:-1] + "B" in hits for c in hits)
                totals.extend(
                    map(str, (wins, len(hits), len(group) - len(valid), paired))
                )
    check(p.locator(".counts tbody td").all_text_contents() == totals, "Wording totals")
    for label, marks in (
        ("Both correct", (True, True)),
        ("Ora only", (True, False)),
        ("GSQ only", (False, True)),
    ):
        hits = [q for q in rows if tuple(correct(q, arm) for arm in arms) == marks]
        links = p.locator("#overlap p").filter(has_text=label).locator("a")
        check(
            links.evaluate_all("aa => aa.map(a => a.hash)")
            == ["#" + q["pair"] for q in hits],
            "Wrong overlap links",
        )
    return len(rows)


def check_ranking(p, folder):
    rows = list(map(json.loads, (folder / "ranking.jsonl").read_bytes().splitlines()))
    p.locator('nav a[href="#race-1-top"]').click()
    p.locator("#race-1-top[open]").wait_for()
    p.evaluate("document.querySelectorAll('details').forEach(t => t.open=true)")
    check(
        p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "Ranking layout",
    )
    check(
        p.evaluate(
            """[...document.querySelectorAll('main a[href^="#"]')].every(a=>document.getElementById(a.hash.slice(1)))"""
        ),
        "Broken ranking link",
    )
    check(
        p.locator(".case .prompt").all_text_contents() == [q["prompt"] for q in rows],
        "Wrong ranking prompt",
    )
    arms = ("ora", "gsq")
    check(
        p.locator(".case .reply").all_text_contents()
        == [q[a]["text"] for q in rows for a in arms],
        "Wrong ranking reply",
    )
    cache = json.loads((folder / "ranking-cache.json").read_bytes())["streams"]
    reverse = json.loads((folder / "ranking-checks.json").read_bytes())["reverse"]
    check(
        p.locator(".repeat").all_text_contents()
        == [
            f"First   {rows[-1][arm]['text']}\nRepeat  {reverse[arm][0]['text']}"
            for arm in arms
        ],
        "Wrong original or replay",
    )
    check(
        p.locator(".cache tbody tr").evaluate_all(
            "(rows) => rows.map(row => Array.from(row.cells, c => c.textContent))"
        )
        == [
            [
                r["id"].removesuffix("/list").split("race-")[1].replace("-", " · "),
                str(r["cached"]),
                str(r["processed"]),
                r["text"],
            ]
            for arm in arms
            for r in cache[arm]
        ],
        "Wrong diagnostic prompt, token counts or reply",
    )
    totals = []
    for arm in arms:
        orders = {}
        for q in rows:
            if q["ask"] == "list" and q[arm]["finish"] == "stop":
                items = q[arm]["text"].split()
                if sorted(items) == sorted(q["order"]):
                    orders[q["case"]] = items
        for place, i in (("first", 0), ("second", 1), ("fourth", 3)):
            group = [q for q in rows if q["ask"] == place]
            direct = {q["case"] for q in group if correct(q, arm)}
            ranked = {
                q["case"]
                for q in group
                if q["case"] in orders and orders[q["case"]][i] == q["expected"]
            }
            totals += [
                str(len(s))
                for s in (
                    direct,
                    ranked,
                    direct & ranked,
                    direct - ranked,
                    ranked - direct,
                )
            ]
    check(p.locator(".places tbody td").all_text_contents() == totals, "Ranking totals")
    return len(rows)


def check_stability(p, folder):
    def grade(q, reply):
        if q["form"] == "list":
            return (
                reply["finish"] == "stop"
                and reply["text"].split() == q["expected"].split()
            )
        return correct({**q, "reply": reply}, "reply")

    rows = list(map(json.loads, (folder / "stability.jsonl").read_bytes().splitlines()))
    p.locator(".outcomes a").first.click()
    p.locator("details.case[open]").wait_for()
    p.evaluate("document.querySelectorAll('details').forEach(t => t.open=true)")
    check(
        p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "Stability layout",
    )
    check(
        p.locator("details.case").evaluate_all("aa => aa.map(a => a.id)")
        == [q["id"] for q in rows],
        "Stability cases",
    )
    check(
        p.locator(".prompt").all_text_contents() == [q["prompt"] for q in rows],
        "Stability inputs",
    )
    check(
        p.locator(".case tbody tr").evaluate_all(
            "(rows) => rows.map(row => Array.from(row.cells, c => c.textContent))"
        )
        == [
            [
                r["direction"],
                str(r["cached"]),
                r["text"],
                "right" if grade(q, r) else "wrong",
                f"{r['finish']} · {r['tokens']}",
            ]
            for q in rows
            for arm in ("muse", "iconoclast")
            for r in q[arm]
        ],
        "Wrong stability reply, reuse count or stop reason",
    )
    cells = []
    for q in rows:
        if q["form"] == "list":
            continue
        cells.append(q["previous"])
        for enabled in (False, True):
            sides = [
                {grade(q, r) for r in q[a] if r["cache_prompt"] is enabled}
                for a in ("muse", "iconoclast")
            ]
            if any(len(side) != 1 for side in sides):
                cells.append("unstable")
            else:
                before, after = [side.pop() for side in sides]
                cells.append((("miss", "gain"), ("loss", "kept"))[before][after])
    check(
        p.locator(".outcomes td").all_text_contents() == cells, "Wrong stability grades"
    )
    return sum(len(q[a]) for q in rows for a in ("muse", "iconoclast"))


def check_checkpoints(p, folder):
    rows = list(
        map(json.loads, (folder / "checkpoints.jsonl").read_bytes().splitlines())
    )
    split = json.loads((folder / "checkpoints-split.json").read_bytes())
    prompts = {q["id"]: q["prompt"] for q in rows}
    p.locator('a[href="#retention-111-python-2A/json"]').click()
    p.locator("details[open]").wait_for()
    p.evaluate("document.querySelectorAll('details').forEach(t => t.open=true)")
    check(
        p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "Checkpoint layout",
    )
    check(
        p.locator(".case .prompt").all_text_contents() == list(prompts.values()),
        "Checkpoint inputs",
    )

    def cells(selector):
        return p.locator(selector).evaluate_all(
            "rows => rows.map(row => Array.from(row.cells, c => c.textContent))"
        )

    expected = []
    counts = []
    for arm in ("ora", "gsq", "gemma"):
        totals = [[0, 0] for _ in range(3)]
        for key in prompts:
            group = [r for r in rows if r["id"] == key and r["arm"] == arm]
            signatures = [
                tuple(r[k] for k in ("text", "finish", "tokens", "cached"))
                for r in group
            ]
            for idx, (left, right) in enumerate(((0, 1), (4, 5), (0, 4))):
                if all(signatures[i] == signatures[i + 2] for i in (left, right)):
                    totals[idx][0] += signatures[left][:3] != signatures[right][:3]
                    totals[idx][1] += 1
        counts.append([f"{a}/{b}" for a, b in totals])
    check(
        cells(".counts tbody tr")
        == [
            [label, *c]
            for label, c in zip(
                ("Muse Ora", "Muse GSQ", "Gemma 31B"), counts, strict=True
            )
        ],
        "Checkpoint totals",
    )
    for key in prompts:
        for r in rows:
            if r["id"] != key:
                continue
            valid = (
                r["text"].split() == r["expected"].split() and r["finish"] == "stop"
                if r["form"] == "list"
                else correct({**r, "r": r}, "r")
            )
            grade = "right" if valid else "wrong"
            if r["finish"] == "length":
                grade = "cut"
            elif (
                r["form"] == "json"
                and r["text"].startswith("```json\n")
                and r["text"].endswith("\n```")
            ):
                bare = {**r, "text": r["text"][8:-4]}
                if correct({**r, "r": bare}, "r"):
                    grade = "format"
            expected.append(
                [
                    f"{r['checkpoints']} · {r['direction'][0].upper()}",
                    str(r["cached"]) if r["cache_prompt"] else "off",
                    " + ".join(map(str, r["chunks"])),
                    r["text"],
                    grade,
                ]
            )
    check(cells(".case tbody tr") == expected, "Prompt groups or answers")
    batch = [
        [n, r["id"].split("-")[-1][:2], r["direction"], r["text"]]
        for n, run in split.items()
        for r in run["replies"]
    ]
    check(cells("#split tbody tr") == batch, "Batch answers")
    return len(expected) + len(batch)


def check_crosscheck(p, folder):
    rows = list(
        map(json.loads, (folder / "crosscheck.jsonl").read_bytes().splitlines())
    )
    prompts = {q["id"]: q["prompt"] for q in rows}
    keys = ("base-a", "edit-a", "base-b", "edit-b")
    p.evaluate("document.querySelectorAll('details').forEach(t => t.open=true)")
    check(
        p.evaluate("document.documentElement.scrollWidth <= innerWidth"),
        "Crosscheck width",
    )
    check(
        p.locator(".case .prompt").all_text_contents() == list(prompts.values()),
        "Crosscheck prompts",
    )

    def cells(selector):
        return p.locator(selector).evaluate_all(
            "rows => rows.map(row => Array.from(row.cells, c => c.textContent))"
        )

    expected = []
    totals = [[0] * 4 for _ in range(6)]
    for key in prompts:
        valid = []
        stable = True
        for cell in keys:
            group = [r for r in rows if r["id"] == key and r["cell"] == cell]
            check(
                [r["direction"] for r in group] == ["forward", "reverse"],
                "Crosscheck order",
            )
            sig = [(r["text"], r["finish"], r["tokens"]) for r in group]
            stable &= sig[0] == sig[1] and sig[0][1] == "stop"
            valid.append(correct({**group[0], "r": group[0], "form": "json"}, "r"))
            for r in group:
                value = integer({"r": r, "form": "json"}, "r")
                expected.append(
                    [
                        cell.replace("-", " ").title(),
                        r["direction"],
                        r["text"],
                        "cut"
                        if r["finish"] == "length"
                        else "format"
                        if value is None
                        else "right"
                        if value == r["expected"]
                        else "wrong",
                    ]
                )
        if stable:
            for t, (a, b) in zip(
                totals, [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (2, 1)], strict=True
            ):
                index = 2 * int(not valid[a]) + int(not valid[b])
                t[index] += 1
    check(cells(".case tbody tr") == expected, "Crosscheck replies")
    check(
        [list(map(int, r[1:])) for r in cells(".counts tbody tr")] == totals,
        "Crosscheck effects",
    )
    check(len(expected) == 192, "Crosscheck count")
    return len(expected)


def personal(browser):
    import run_lectio as cli
    import show_lectio

    seed = 101
    answers = [
        {
            "id": cli.code(q),
            "prompt_sha": q["prompt_sha"],
            "text": q["expected"],
            "finish": "stop",
        }
        for q in cli.questions(seed)
    ]
    attack = "</script><img src=x onerror=alert(1)>"
    changed = [{**answers[0], "text": attack}, *answers[1:]]
    changed[41] = {**answers[41], "finish": "length"}
    changed = [
        {**a, "model": "Local " + attack, "url": "http://127.0.0.1:7654"}
        for a in changed
    ]
    with tempfile.TemporaryDirectory() as root:
        for reference in (None, answers):
            rows, _ = cli.evaluate(seed, changed, reference)
            arms = ["trial"] if not reference else ["reference", "trial"]
            path = Path(root) / "report.html"
            path.write_bytes(show_lectio.page(rows, arms))
            errors = []
            p = open_page(browser, path, 320, errors)
            check(p.locator("#study").count() == 0, "No borrowed claims")
            check(
                "Local " + attack in p.locator("#invalid").text_content()
                and "127.0.0.1:7654" not in p.content(),
                "Report model name and omit endpoint",
            )
            check(not p.is_visible("#tokens"), "Scores only when observed")
            check(
                p.locator("img").count() == 0
                and attack in p.locator("#raw").text_content(),
                "Untrusted text",
            )
            check(
                p.locator("#answers .wrong").text_content() == "Invalid",
                "Invalid response",
            )
            check(
                "1 cut off at the token limit, 1 stopped with the wrong format."
                in p.locator("#invalid").text_content(),
                "Stopped or cut off",
            )
            p.locator("#next").click()
            check(p.locator("#answers .wrong").text_content() == "Cut off", "Cutoff")
            check(
                p.evaluate("document.documentElement.scrollWidth<=innerWidth"), "Width"
            )
            p.close()
            check(not errors, str(errors))
    print("Both personal report formats passed with an HTML reply")


if __name__ == "__main__":
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 1100):
            check_run(browser, Path(sys.argv[1]) if len(sys.argv) > 1 else HERE, width)
        personal(browser)
        browser.close()
