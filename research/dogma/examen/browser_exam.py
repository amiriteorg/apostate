# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the actual UI offline at mobile and desktop widths with Playwright."""

import json
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
TASKS = ("balance", "python", "route", "setting")
ARMS = ("base", "attention", "mlp", "full")


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def exercise(browser, folder, width):
    page = browser.new_page(
        viewport={"width": width, "height": 920},
        offline=True,
        color_scheme="dark" if width == 390 else "light",
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda req: (
            errors.append(req.url) if req.url.startswith(("http:", "https:")) else None
        ),
    )
    root = (folder / "index.html").resolve().as_uri()
    page.goto(root)
    page.set_default_timeout(2500)
    rows = {
        r["id"]: r
        for r in map(json.loads, (folder / "results.jsonl").read_bytes().splitlines())
    }
    report = json.loads((folder / "scores.json").read_bytes())
    whole = {
        r["id"]: r
        for r in map(json.loads, (folder / "balances.jsonl").read_bytes().splitlines())
    }
    check(len(rows) == 80 and len(whole) == 20, "Record count")
    for section in page.locator("summary").all():
        section.click()
    fresh = list(
        map(json.loads, (folder / "replication.jsonl").read_bytes().splitlines())
    )
    shown = page.locator("#fresh tbody").evaluate(
        "t=>[...t.rows].map(r=>[...r.cells].map(c=>c.textContent))"
    )
    check(len(shown) == len(fresh) == 20, "New transactions")
    for r, values in zip(fresh, shown, strict=True):
        check(
            values
            == [
                r["solution"].split(" = ")[0],
                r["amount"],
                r["direct"]["text"],
                r["whole"]["text"],
            ],
            "Full balance comparison",
        )
    ids = set()
    for task in ("all", *TASKS):
        page.select_option("#group", task)
        totals = page.locator("#totals tbody").evaluate(
            "t=>[...t.rows].map(r=>[...r.cells].slice(1).map(c=>c.textContent))"
        )
        changes = []
        for i, k in enumerate(ARMS):
            v = report["runs"][k][task]
            expected = [
                str(v["correct"]),
                str(v["both"]),
                str(len(v["gains"])) if i else "–",
                str(len(v["losses"])) if i else "–",
            ]
            check(totals[i] == expected, "Bad totals " + task + k)
            changes.extend(v["losses"] + v["gains"])
        targets = page.evaluate("""() => {
          const menu=document.getElementById('changes');
          return [...menu.options].slice(1).map(option=>{
            menu.selectedIndex=option.index;
            menu.dispatchEvent(new Event('change'));
            return document.getElementById('link').hash.slice(6).replace('/','-');
          });
        }""")
        check(targets == changes, "Changed grade links " + task)
        check(page.is_visible("#review") == bool(changes), "Empty review " + task)
        if task == "all":
            continue
        # Click both sides of each pair. Read rendered nodes, not the embedded JSON.
        cases = page.evaluate("""() => {
          const el=k=>document.getElementById(k), out=[];
          for (let i=0;i<10;i++) {
            for(const side of ['a','b']) {
              el(side).click();
              const id=el('link').hash.slice(6).replace('/','-');
              out.push([id,el('prompt').textContent,el('prompt').querySelector('mark').textContent,
                  el('solution').textContent,el('whole').textContent,el('whole').hidden,
                  [...el('answers').tBodies[0].rows].map(r=>r.querySelector('.active').textContent),
                  el('raw').textContent, document.documentElement.scrollWidth>innerWidth]);
            }
            el('next').click();
          }
          return out;
        }""")
        for (
            key,
            prompt,
            changed,
            solution,
            extra,
            hidden,
            values,
            raw,
            overflow,
        ) in cases:
            check(key not in ids and key in rows, "Missing or repeated question " + key)
            r = rows[key]
            ids.add(key)
            check(r["task"] == task and not overflow, "Width or group " + key)
            check(
                r["prompt"] == prompt and r["solution"] in solution,
                "Prompt or solution " + key,
            )
            other = rows[r["pair"] + ("-a" if r["side"] == "b" else "-b")]
            check(
                [x for x, y in zip(prompt, other["prompt"], strict=True) if x != y]
                == [changed],
                "Highlight " + key,
            )
            check(hidden == (task != "balance"), "Wrong follow-up " + key)
            if task == "balance":
                check(
                    whole[key]["expected"] in extra
                    and json.dumps(whole[key]["whole"]["text"]) in extra,
                    "Balance reply",
                )
            check(values[0] == r["expected"], "Answer key " + key)
            for i, a in enumerate(ARMS, 1):
                ans = r[a]
                expected = (
                    ans["value"] + ("" if ans["right"] else " ×")
                    if ans["value"] is not None
                    else "Invalid"
                )
                check(values[i] == expected, "Reply " + key + a)
                check(
                    json.dumps(ans["text"], ensure_ascii=False)
                    in raw.splitlines()[i - 1],
                    "Output " + key + a,
                )
    check(ids == rows.keys(), "Coverage")
    page.goto(root + "#pair/python-6/b")
    page.wait_for_function(
        "document.getElementById('b').getAttribute('aria-pressed')==='true' && document.getElementById('group').value==='python'"
    )
    check(
        page.locator("#prompt").text_content() == rows["python-6-b"]["prompt"],
        "Deep link",
    )
    page.locator("#prev").click()
    check(page.locator("#link").get_attribute("href") == "#pair/python-5/b", "Previous")
    check(page.locator("a[download]").get_attribute("href") == "examen.zip", "Kit link")
    page.close()
    check(not errors, str(errors))
    print(width, len(ids), "prompts checked offline across four runs")


def personal(browser):
    import examen as ex
    import reader
    import trial

    with tempfile.TemporaryDirectory() as tmp:
        qs = ex.panel(22)
        attack = "</script><img src=x onerror=alert(1)>"
        rows = [{**ex.public(q), "text": q["expected"], "finish": "stop"} for q in qs]
        rows[0]["text"] = attack
        page = browser.new_page(viewport={"width": 320, "height": 740}, offline=True)
        page.set_default_timeout(2500)
        data = trial.evaluate(qs, rows, 22)
        path = Path(tmp) / "trial.html"
        path.write_bytes(reader.page(qs, {"Trial": data}, 22))
        page.goto(path.as_uri())
        check(
            page.locator("img").count() == 0
            and attack in page.locator("#raw").text_content(),
            "Untrusted text",
        )
        check(page.locator("#answers .invalid").count() == 1, "Invalid reply")
        check(not page.is_visible("#review"), "No comparison")
        check(
            page.locator("#study").count() == 0, "No borrowed claims in custom reports"
        )
        check(
            page.evaluate("document.documentElement.scrollWidth<=innerWidth"), "Width"
        )
        page.close()
        print("Checked an independent seed and a reply containing HTML")


if __name__ == "__main__":
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 1100):
            exercise(browser, Path(sys.argv[1]) if len(sys.argv) > 1 else HERE, width)
        personal(browser)
        browser.close()
