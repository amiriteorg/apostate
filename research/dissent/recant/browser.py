# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the optional offline browser and importer checks."""

import json

from playwright.sync_api import expect, sync_playwright

import cases
import study


def test(path, example):
    prompts = [text for _, text in study.questions()]
    rows = [json.loads(line) for line in example.read_bytes().splitlines()]
    stats = study.score(rows)[0]
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = b.new_page(viewport={"width": width, "height": 920}, offline=True)
            p.set_default_timeout(4000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    errors.append(r.url) if not r.url.startswith("file:") else None
                ),
            )
            p.goto(path.as_uri() + "#canal/0/missing/stock")
            assert p.input_value("#topic") == "canal"
            assert p.locator("#passage mark").count() == 0
            assert p.evaluate("arms.flatMap(k=>indices.map(i=>prompt(i,k)))") == prompts
            p.locator("#source button").first.click()
            assert p.locator("#passage mark").count() == 1
            p.locator("#source button").nth(1).click()
            assert p.url.endswith("/reversed/stock")
            p.locator("#hint button").last.click()
            assert p.url.endswith("/guided")
            p.reload()
            assert p.text_content("#instruction") == cases.GUIDE and p.is_visible(
                "#instruction"
            )
            assert p.text_content("#prompt").startswith(cases.GUIDE)
            p.locator("#hint button").nth(2).click()
            assert p.url.endswith("/neutral")
            p.click("#other")
            assert p.url.endswith("#canal/1/reversed/neutral")
            for section in ("breakdown", "overall", "otherModels", "raw", "local"):
                p.locator("#" + section + " summary").click()
            selected = set()
            for _ in range(8):
                p.click("#qnext")
                assert p.evaluate("hasQwen(current) && mode==='stock'")
                selected.add(p.url)
            assert len(selected) == 8
            if p.is_visible("#qchange"):
                p.click("#qchange")
                assert p.evaluate("edited(current)")
            for model in ["gemma", "small"]:
                p.select_option("#model", model)
                if p.is_visible("#next"):
                    p.click("#next")
                    assert p.text_content("#reference").startswith("Unsupported")
                if p.is_visible("#flip"):
                    p.click("#flip")
                    assert p.evaluate("changed(current)")
                if p.is_visible("#effect"):
                    p.click("#effect")
                    assert p.evaluate("effect(current) && mode==='guided'")
                result = p.evaluate("""() => {
                  for (const i of indices){
                    const r=rows[i]
                    current=i;mode="stock";draw()
                    if(el("question").textContent!==r.question ||
                       el("passage").textContent!==r.passage ||
                       el("topic").value!==r.key.split("/")[0])return i+" text"
                    const before=el("passage").textContent
                    buttons("hint")[1-firstClaim(i)].click()
                    if(mode!=="opposite"||el("passage").textContent!==before ||
                       el("prompt").textContent!==prompt(i,"opposite"))return i+" hint"
                    if(el("grid").rows.length!==6||el("scores").rows.length!==5)return i+" comparison"
                    if(el("otherGrid").rows.length!==(hasQwen(i)?5:2))return i+" other"
                    if(hasQwen(i)&&[1,2,3].some(j=>el("otherGrid").rows[2].cells[j].textContent!==el("otherGrid").rows[4].cells[j].textContent))return i+" restoration"
                    if(document.documentElement.scrollWidth>innerWidth)return i+" layout"
                  }
                  return "OK"
                }""")
                assert result == "OK", (width, model, result)
            p.goto(path.as_uri() + "#control/stamp")
            p.locator("#controlText").wait_for()
            for item in study.ordinary():
                p.select_option("#chooseControl", item["key"])
                assert p.text_content("#controlText") == item["passage"]
                cells = p.locator("#controlGrid td").all_text_contents()
                assert len(cells) == 4 and cells[1] == cells[3]
            p.locator("#controlNotice a").last.click()
            expect(p.locator("#chooseControl")).to_have_value("kitchen")
            assert p.locator("#controlGrid td").all_text_contents() == [
                "UNKNOWN",
                "UNKNOWN",
                "oats",
                "UNKNOWN",
            ]
            p.set_input_files("#upload", example)
            p.get_by_text("Loaded 288 replies.", exact=False).wait_for()
            assert p.input_value("#model") == "mine"
            assert p.evaluate("JSON.stringify(data.mine)===JSON.stringify(data.small)")
            expected = [
                [r["triples"], r["unsupported"], r["lost"]] for r in stats.values()
            ]
            assert (
                p.evaluate(
                    "Array.from(el('scores').rows,r=>Array.from(r.cells).slice(1).map(c=>+c.textContent))"
                )
                == expected
            )
            for bad in [
                b"{}",
                example.read_bytes().replace(b"SmolLM2", b"OtherRun", 1),
                b"\n".join(
                    json.dumps({**r, "questions": "wrong"}).encode() for r in rows
                ),
                example.read_bytes().replace(b"stock/ballot", b"trial/ballot", 1),
            ]:
                p.evaluate("el('status').textContent=''")
                p.set_input_files(
                    "#upload",
                    {"name": "bad.jsonl", "mimeType": "text/plain", "buffer": bad},
                )
                p.get_by_text("Could not read the file.", exact=False).wait_for()
                assert p.evaluate(
                    "JSON.stringify(data.mine)===JSON.stringify(data.small)"
                )
            assert p.evaluate("document.documentElement.scrollWidth") <= width
            assert not errors, errors[:2]
            print(
                width,
                "px, all prompts, toggles, question changes, import, malformed file and offline check OK",
            )
            p.close()
        b.close()


if __name__ == "__main__":
    test(cases.HERE / "index.html", cases.HERE / "example.jsonl")
