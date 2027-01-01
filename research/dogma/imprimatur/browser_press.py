# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the public or a private reader with networking disabled."""

import argparse
from pathlib import Path

import imprimatur as imp
from playwright.sync_api import sync_playwright


def exercise(page, path, published):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            errors.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    url = path.resolve().as_uri()
    page.goto(url)
    assert not errors, errors
    assert page.locator("#study").is_visible() == published
    assert page.locator("#link").is_visible() == published
    assert page.locator("#cells button").count() in (3, 9)
    if published:
        assert page.locator("#pred li").count() == 4
        link = page.get_attribute("#link", "href")
        question = page.text_content("#prompt")
        page.click("#next")
        assert page.text_content("#prompt") != question
        page.goto(url + link)
        page.wait_for_function(
            "q => document.querySelector('#prompt').textContent===q", arg=question
        )
        page.select_option("#run", "3")
        page.locator("#cells button").nth(5).click()
        assert page.get_attribute("#link", "href").startswith("#answer/3/12/")
        page.click("#prev")
    rows = page.evaluate("""()=>{
      const out=[];
      for(let i=0;i<runs.length;++i){
        ix=i;
        for(let j=0;j<cases.length;++j){
          jx=j;
          for(const tag of (quick?["00","11","22"]:["00","01","02","10","11","12","20","21","22"])){
            cell=tag; show();
            const r=runs[i],answer=r.run.answers[id()],row=$("outputs").rows[sets[r.name].indexOf(r.run)];
            const button=$("cells").querySelector('[aria-pressed=true]');
            out.push([i,id(),$("prompt").textContent,JSON.parse(row.cells[1].textContent),
              button.textContent.startsWith("✓"),$("verdict").textContent]);
          }
        }
      }
      return out;
    }""")
    if published:
        pairs = imp.lines((path.parent / "pairs.jsonl").read_bytes())
        lookup = {(r["model"], r["id"]): r for r in pairs}
        assert len(rows) == 648
        for i, k, prompt, text, correct, answer in rows:
            p = lookup[imp.MODELS[i // 2], k]
            r = p[imp.ARMS[i % 2]]
            assert (
                p["prompt"] == prompt and text == r["text"] and correct == r["right"]
            ), (i, k)
            assert answer.endswith(p["expected"] + " = " + imp.LABELS[p["correct"]])
    page.click("#make")
    expected = imp.panel(imp.lines(imp.read("example.jsonl")), imp.SAMPLE)
    assert page.locator(".try pre").all_text_contents() == [
        q["prompt"] for q in expected
    ]
    fields = page.locator("#tryRows select")
    for j, q in enumerate(expected):
        fields.nth(j).select_option(q["expected"])
    assert "none recorded" in page.text_content("#response")
    assert "All three" in page.text_content("#response")
    fields.nth(1).select_option("N")
    assert "Flagged" in page.text_content("#response")
    fields.nth(0).select_option("-")
    assert "unreadable" in page.text_content("#response")
    page.fill("#question", "<img src=x> A local test")
    assert not page.locator(".try").count()
    page.click("#make")
    assert not page.locator("img").count()
    for w in (320, 390, 1100):
        page.set_viewport_size({"width": w, "height": 920})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
    page.fill("#options input:first-child", "close")
    page.click("#make")
    assert "different choices" in page.text_content("#message")
    assert not errors, errors
    print(len(rows), "replies checked offline at three widths")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, nargs="?", default=imp.HERE / "index.html")
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    with sync_playwright() as api:
        browser = api.chromium.launch()
        try:
            page = browser.new_page(offline=True)
            page.set_default_timeout(3700)
            exercise(page, args.path, not args.private)
        finally:
            browser.close()
