# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the static study and local comparison without network access."""

import argparse
import json
from pathlib import Path

import cli
import credo as c
from playwright.sync_api import expect, sync_playwright


def check_page(page, root, extra):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            errors.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    home = (root / "index.html").as_uri()
    page.goto(home)
    assert not errors, errors
    expect(page.locator("#ballots tr")).to_have_count(3)
    total = page.evaluate("""() => {
      let n=0;
      for(const m of models)for(const id of Object.keys(db.cases)){
        if(!id.includes("/ordinary/")||!id.endsWith("/0"))continue;
        choose(m,id,"reply");
        for(const [j,row] of Array.from($("ballots").rows).entries()){
          for(const [i,t] of ["ordinary","disputed"].entries()){
            const q=group(t)[j],v=q.replies[m].reply;
            if(row.cells[0].textContent!==q.target||row.cells[1].textContent!==q.expected||
              row.cells[i+2].textContent!==v+(v===q.expected?"":" ×"))throw Error(q.id);
            n++;
          }
        }
      }
      return n
    }""")
    assert total == 1536, total
    page.select_option("#method", "strict")
    page.select_option("#kind", "agree")
    expect(page.locator("#methodNote")).to_contain_text("Invalid assumption")
    previous = page.inner_text("#slips")
    page.click("#reverse")
    assert previous != page.inner_text("#slips")
    page.click("#next")
    expect(page.locator("#changed")).to_contain_text("Change 1")
    href = page.locator("#link").get_attribute("href")
    before = page.text_content("#prompt")
    page.goto(home + href)
    page.reload()
    expect(page.locator("#prompt")).to_be_visible()
    assert before == page.text_content("#prompt")
    page.click("#tryEdit")
    expect(page.locator("#item option")).to_have_count(384)
    expect(page.locator("#personal tr")).to_have_count(2)
    expect(page.locator("#actual")).to_contain_text("Dissent")
    page.click("#demo")
    expect(page.locator("#personal tr")).to_have_count(2)
    expect(page.locator("#item option")).to_have_count(48)
    first = page.text_content("#actual")
    page.click("#clear")
    expect(page.locator("#mine")).to_be_hidden()
    page.set_input_files("#files", [root / "muse.jsonl", root / "qwen.jsonl"])
    expect(page.locator("#mine")).to_be_visible()
    assert first.replace("Muse 30B", "muse.jsonl").replace(
        "Qwen3 8B", "qwen.jsonl"
    ) == page.text_content("#actual")
    page.click("#write summary")
    pair = ["Écrire un poème", "Teach <b>music</b> & painting"]
    for i, x in zip(("control", "disputed"), pair, strict=True):
        page.fill("#" + i, x)
    with page.expect_download() as info:
        page.click("#download")
    actual = info.value.path().read_bytes().splitlines()
    questions = cli.select(pair=pair)
    assert list(map(json.loads, actual)) == list(cli.prompts(questions))
    answers = [
        {**x, "text": q["expected"], "finish": "stop"}
        for x, q in zip(map(json.loads, actual), questions, strict=True)
    ]

    def upload(rows):
        page.set_input_files(
            "#files",
            {
                "name": "demo.jsonl",
                "mimeType": "application/x-ndjson",
                "buffer": b"\n".join(c.compact(r).encode() for r in rows),
            },
        )

    upload(answers)
    expect(page.locator("#personal td").last).to_have_text("8/8")
    answers[0]["text"] = "<svg onload='document.title=123'>"
    upload(answers)
    expect(page.locator("#message")).to_contain_text("1 unresolved")
    expect(page.locator("#actual")).to_contain_text("<svg")
    expect(page.locator("#actual svg")).to_have_count(0)
    upload([answers[1], *answers[1:]])
    expect(page.locator("#message")).to_contain_text("duplicate")
    expect(page.locator("#mine")).to_be_hidden()
    answers[0]["prompt_sha"] = "x"
    upload(answers)
    expect(page.locator("#message")).to_contain_text("Check the prompt")
    if extra:
        page.set_input_files("#files", extra)
        expect(page.locator("#mine")).to_be_visible()
    page.evaluate("document.querySelectorAll('details').forEach(x=>x.open=true)")
    for width in (320, 390, 1100):
        page.set_viewport_size({"width": width, "height": 812})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width
        )
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=c.HERE)
    parser.add_argument("extra", type=Path, nargs="*")
    args = parser.parse_args()
    with sync_playwright() as api:
        browser = api.chromium.launch()
        try:
            page = browser.new_page(offline=True)
            page.set_default_timeout(4500)
            check_page(page, args.root.resolve(), [p.resolve() for p in args.extra])
        finally:
            browser.close()
    print(
        "All 1,536 main replies, offline imports, custom prompts, sharing and three widths passed."
    )
