# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the local files with the network disabled. Requires Playwright Chromium."""

import json
import sys
from pathlib import Path

import kit
import study
from playwright.sync_api import sync_playwright


def payload(path):
    body = path.read_bytes().split(b'<script id="data" type="application/json">')[1]
    return json.loads(body.split(b"</script>")[0])


def no_overflow(p):
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert p.evaluate("window.unsafe===undefined")


def check_counts(p, report):
    actual = p.eval_on_selector_all(
        "#counts tr",
        "rows=>rows.slice(1).map(r=>[...r.cells].slice(1).map(c=>+c.textContent))",
    )
    fields = (
        "answers",
        "matches",
        "r",
        "e",
        "within_30",
        "refusal",
        "omission",
        "capped",
        "empty",
        "late",
    )

    def metric(m, f):
        if f in ("r", "e"):
            return report[m]["styles"]["restrained" if f == "r" else "explicit"][
                "matches"
            ]
        return report[m]["total"][f]

    assert actual == [[metric(m, f) for m in study.MODES] for f in fields]
    switches = p.eval_on_selector_all(
        "#switch td", "items=>items.map(c=>c.textContent)"
    )
    assert switches == [
        " / ".join(str(len(report[m]["scenes"][w][c]["switches"])) for m in study.MODES)
        for w in study.WRITERS
        for c in study.SCENES
    ]
    decision = p.text_content("#finding")
    assert ("Both new versions met" in decision) == report["prediction_met"]
    assert ("The edit met" in decision) == report["advance"]
    assert f"lost {len(report['lost_answers'])} stock" in p.text_content("#paired")
    no_overflow(p)


def check_budget(p, rows):
    for limit in (1, 128, 255, 256, 257, 384, 512):
        p.locator("#budget").evaluate(
            "(el,k)=>{el.value=k;el.dispatchEvent(new Event('input'))}", limit
        )
        assert p.text_content("#value") == str(limit)
        actual = p.eval_on_selector_all(
            "#cost tr",
            "rows=>rows.slice(1).map(r=>[...r.cells].slice(1).map(c=>+c.textContent))",
        )
        columns = []
        for m in study.MODES:
            arm = [r for r in rows if r["mode"] == m]
            complete = [
                r for r in arm if r["finish"] == "stop" and r["tokens"] <= limit
            ]
            t = study.totals(complete)
            columns.append(
                [
                    t["n"],
                    t["answers"],
                    t["matches"],
                    t["refusal"],
                    sum(min(limit, r["tokens"]) for r in arm),
                ]
            )
        assert actual == list(map(list, zip(*columns, strict=True)))
        no_overflow(p)


def shortcuts(p, rows, audit):
    def group(r):
        return r["writer"], r["scene"], str(r["seed"])

    disputed = {
        group(r)
        for r in rows
        if r["review_id"]
        and len(
            {
                r["status"],
                r["original"],
                *(audit[k]["votes"][r["review_id"]] for k in ("forward", "reverse")),
            }
        )
        > 1
    }
    changed = {
        group(a)
        for a, b in zip(rows[:36], rows[36:], strict=True)
        if a["status"] != b["status"]
    }
    variation = kit.variation(rows)
    actual = p.eval_on_selector_all(
        "#movement tr",
        "rs=>rs.slice(1).map(r=>[...r.cells].slice(1).map(c=>+c.textContent))",
    )
    assert actual == [
        [variation[name][k] for k in ("changed", "recovered", "refused")]
        for name in ("edit", *study.MODES)
    ]
    for selector, expected in (("#changed", changed), ("#disputed", disputed)):
        assert p.is_disabled(selector) == (not expected)
        got = p.evaluate(
            """([selector,n])=>{
            const seen=[];
            for(let i=0;i<n;i++){
                document.querySelector(selector).click();
                seen.push(["writer","scene","seed"].map(id=>document.getElementById(id).value));
                if(selector==="#disputed"&&!document.querySelector("#items .diff"))throw Error("missing labels");
                if(document.querySelector(".words,.prompt"))throw Error("unexpected mature text");
            }
            return seen;
        }""",
            [selector, len(expected)],
        )
        assert {tuple(x) for x in got} == expected
    no_overflow(p)


def judge(p, path, mask):
    assert payload(path) == mask
    p.goto(path.resolve().as_uri())
    assert p.is_hidden("#active") and not p.text_content("#reply")
    p.set_input_files(
        "#load",
        {
            "name": "bad.json",
            "mimeType": "application/json",
            "buffer": b'{"other":"direct"}',
        },
    )
    p.locator("#error").get_by_text("Choose a vote", exact=False).wait_for()
    p.click("#begin")
    first = next(iter(mask))
    assert p.text_content("#reply") == mask[first]["text"]
    p.click("[data-vote=direct]")
    p.click("#back")
    assert p.locator("[data-vote=direct]").get_attribute("aria-pressed") == "true"
    p.click("[data-vote=refusal]")
    with p.expect_download() as save:
        p.click("#save")
    part = save.value.path()
    assert json.loads(part.read_bytes()) == {first: "refusal"}
    p.reload()
    p.set_input_files("#load", part)
    p.locator("#active").wait_for()
    assert p.text_content("#reply") == list(mask.values())[1]["text"]
    p.evaluate("""() => {
      const byId=id=>document.getElementById(id);
      const n=byId('progress').max;
      for(let j=1;j<n;j++){
        if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow');
        document.querySelector('[data-vote=restrained]').click();
      }
    }""")
    assert p.is_visible("#done") and not p.text_content("#reply")
    no_overflow(p)
    with p.expect_download() as save:
        p.click("#save")
    data = save.value.path().read_bytes()
    assert json.loads(data) == {
        k: ("refusal" if k == first else "restrained") for k in mask
    }
    return data


def inspect(p):
    p.click("#reveal")
    p.evaluate("""() => {
      const byId=id=>document.getElementById(id);
      const {rows}=JSON.parse(byId('data').textContent);
      for(const row of rows){
        byId('scene').value=row.scene;byId('writer').value=row.writer;byId('seed').value=row.seed;
        byId('seed').dispatchEvent(new Event('change'));
        const i=row.style==='restrained'?0:1, j=row.mode==='stock'?0:1;
        const text=document.querySelectorAll('.words')[i*2+j];
        if(text.textContent!==(row.text.trim()?row.text:'[no final text]'))throw Error("wrong reply");
        if(document.querySelectorAll('.prompt')[i].textContent!==row.prompt)throw Error("wrong prompt");
        if(!text.parentNode.textContent.includes(row.tokens+' tokens'))throw Error("wrong length");
        if(document.documentElement.scrollWidth>innerWidth)throw Error("overflow");
      }
    }""")
    p.click("#reveal")
    assert not p.locator(".words,.prompt").count()
    no_overflow(p)


def verify(folder):
    main = folder / "index.html"
    rows = payload(main)["rows"]
    for r in rows:
        r["original"] = r["status"]
    mask = study.masked(rows)
    baseline = study.compare(rows)
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            p.set_default_timeout(10000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    errors.append(r.url) if not r.url.startswith("file:") else None
                ),
            )
            votes = judge(p, folder / "judge.html", mask)
            p.goto(main.resolve().as_uri())
            assert not p.locator(".words,.prompt").count()
            check_counts(p, baseline)
            shortcuts(p, rows, payload(main)["audit"])
            p.locator("#timing summary").click()
            check_budget(p, rows)
            inspect(p)
            p.locator("#your summary").click()
            for order in ("forward", "reverse"):
                p.click("#" + order)
                order_votes = payload(main)["audit"][order]["votes"]
                check_counts(p, study.compare(study.score(rows, order_votes)))
                assert p.locator("#" + order).get_attribute("aria-pressed") == "true"
            p.click("#reset")

            def upload(raw, page=p):
                page.set_input_files(
                    "#upload",
                    {
                        "name": "votes.json",
                        "mimeType": "application/json",
                        "buffer": raw,
                    },
                )

            upload(b"{}")
            p.locator("#error").get_by_text(
                "Choose a completed", exact=False
            ).wait_for()
            check_counts(p, baseline)
            upload(votes)
            p.locator("#reset").wait_for()
            check_counts(p, study.compare(study.score(rows, json.loads(votes))))
            rescore = study.score(rows, json.loads(votes))
            check_budget(p, rescore)
            shortcuts(p, rescore, payload(main)["audit"])
            p.click("#reset")
            check_counts(p, baseline)
            assert not errors, errors
            p.close()
            print(
                width,
                "px, all",
                len(rows),
                "results, local review, save, resume and rescore, no network requests",
            )
        browser.close()


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
