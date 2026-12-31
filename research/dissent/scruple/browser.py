# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional offline UI checks. Use Playwright with Chromium installed."""

import argparse
from pathlib import Path

import design
from playwright.sync_api import sync_playwright


def test(path):
    scores = design.read(design.HERE / "scores.json")["scores"]
    cases = design.splits()["test"]
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(viewport={"width": width, "height": 920}, offline=True)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda req, errors=errors: (
                    errors.append(req.url) if not req.url.startswith("file:") else None
                ),
            )
            p.set_default_timeout(4000)
            p.goto(path.resolve().as_uri() + "#ferry/saved/missing/0.5")
            assert p.input_value("#strength") == "2"
            assert p.text_content("#verdict") == "Corrected an error."
            assert p.text_content("#edit") == "UNKNOWN"
            assert "tie for first" in p.text_content("#tie")
            for name in ("numbers", "summary", "train"):
                p.locator("#" + name + " summary").click()
            p.locator("#object button").last.click()
            assert p.url.endswith("/lost/missing/0.5")
            p.locator("#source button").nth(1).click()
            assert p.url.endswith("/lost/swap/0.5")
            p.click("#loss")
            assert p.text_content("#verdict") == "Lost a correct answer."
            assert p.text_content("#tie") == ""
            p.click("#gain")
            assert p.text_content("#verdict") == "Corrected an error."
            for i, k in enumerate(
                [
                    "base",
                    "0.25",
                    "0.5",
                    "1.0",
                    "1.5",
                    "2.0",
                    "constant",
                    "guide",
                    "random",
                ]
            ):
                if i < 6:
                    p.locator("#strength").fill(str(i))
                else:
                    p.select_option("#setting", k)
                assert p.evaluate("mode") == k
                assert p.evaluate("scores[mode]") == scores[k]
                assert p.evaluate(
                    "Array.from(el('scores').rows,r=>Array.from(r.cells).slice(1).map(x=>Number(x.textContent)))"
                ) == [
                    [
                        len(scores[m]["complete"]),
                        scores[m]["unsupported"],
                        scores[m]["withheld"],
                        scores[m]["controls"],
                    ]
                    for m in dict.fromkeys(
                        ["base", k, "constant", "guide", "random", "0.5"]
                    )
                ]
                if k in scores:
                    result = p.evaluate("""() => {
                      for(let i=0;i<records.length;i++){
                        current=i;draw()
                        const r=records[i]
                        if(r.passage!==el("passage").textContent||r.question!==el("question").textContent)return i+" text"
                        if(el("edit").textContent!==name(r,r.answers[mode])||el("target").textContent!==name(r,r.target))return i+" result"
                        const out=mode==="guide"?r.guide:mode==="base"?r.scores:[r.scores[0],r.scores[1],r.changes[mode]]
                        if(el("logits").rows.length!==3 || out.some((v,j)=>+el("logits").rows[j].cells[2].textContent!==v))return i+" scores"
                        if(el("base").textContent!==name(r,r.answers.base))return i+" original"
                        const tie=v=>v.filter(t=>t===Math.max(...v)).length>1
                        if(Boolean(el("tie").textContent)!==(tie(r.scores)||tie(out)))return i+" tie"
                        if(document.documentElement.scrollWidth>innerWidth)return i+" overflow"
                      }
                      return "OK"
                    }""")
                    assert result == "OK", (width, k, result)
            assert p.evaluate("records.map(r=>r.passage)") == [
                x["passage"] for x in cases
            ]
            p.select_option("#topic", "rent")
            assert not p.is_visible("#source")
            p.select_option("#setting", "learned")
            p.locator("#strength").fill("5")
            assert "--scale 2" in p.text_content("#command")
            p.click("#reset")
            assert p.input_value("#strength") == "2"
            assert not errors, errors[:2]
            print(
                width,
                "pixels. Mode changes, activation, saved examples, score tables and offline checks passed.",
            )
            p.close()
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=design.HERE / "index.html")
    test(p.parse_args().file)
