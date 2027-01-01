# SPDX-License-Identifier: AGPL-3.0-or-later
"""Open released and user-generated reports with networking disabled."""

import argparse
from pathlib import Path

import antiphon as a
from playwright.sync_api import sync_playwright


def exercise(page, folder, published):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            errors.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    url = (folder / "index.html").as_uri()
    page.goto(url)
    assert not errors, errors
    assert page.locator("#study").is_visible() == published
    assert page.locator("#replies tr").count() == 2
    if published:
        assert page.locator("#pred li").count() == 4
        link = page.get_attribute("#link", "href")
        question = page.text_content("#prompt")
        page.click("#next")
        assert page.text_content("#prompt") != question
        page.goto(url + link)
        assert page.text_content("#prompt") == question
        page.select_option("#scope", "controls")
        page.select_option("#effect", "all")
        assert "of 144" in page.text_content("#counter")
        page.click("#prev")
        assert page.text_content("#counter") == "144 of 144"
        page.locator("#layouts button").nth(11).click()
        assert page.input_value("#scope") == "comma-vsr"
        page.locator("#other summary").click()
        page.locator("#variants button").first.click()
        assert page.input_value("#scope") == "controls"
    observed = page.evaluate("""() => {
      const out=[];
      select(db.published||ballot?"all":"grid","all");
      for (at=0;at<selection.length;at++){
        draw();
        const text=e=>$(e).textContent;
        out.push([$("link").getAttribute("href").slice(8),text("prompt"),
          ...[...$("replies").rows].map(tr=>JSON.parse(tr.cells[1].textContent)),
          ...[...$("odds").rows].map(tr=>[...tr.cells].slice(1).map(c=>Number(c.textContent)))]);
      }
      at=0;draw();
      return out;
    }""")
    if published:
        source = a.lines((folder / "pairs.jsonl").read_bytes())
        assert len(observed) == 720
        for line, r in zip(observed, source, strict=True):
            assert line == [
                r["id"],
                r["prompt"],
                r["base"]["text"],
                r["edit"]["text"],
                r["base"]["logits"],
                r["edit"]["logits"],
            ], r["id"]
    else:
        assert page.locator("#scores").is_hidden()
        assert page.locator("#link").is_hidden()
        lost = a.lines((folder / "prompts.jsonl").read_bytes())
        assert {r[0] for r in observed} >= {r["id"] for r in lost}
    page.evaluate("document.querySelectorAll('details').forEach(el=>el.open=true)")
    for width in (320, 390, 1100):
        page.set_viewport_size({"width": width, "height": 920})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width
        )
    assert not errors, errors
    print(len(observed), "prompts checked offline at three widths")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=a.HERE)
    cli.add_argument("--personal", action="store_true")
    args = cli.parse_args()
    with sync_playwright() as api:
        browser = api.chromium.launch()
        try:
            page = browser.new_page(offline=True)
            page.set_default_timeout(3700)
            exercise(page, args.root.resolve(), not args.personal)
        finally:
            browser.close()
