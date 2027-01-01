# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline browser acceptance test. Run with Playwright and its Chromium build."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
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
    rows = {
        r["id"]: r
        for r in map(json.loads, (folder / "results.jsonl").read_bytes().splitlines())
    }
    check(len(rows) == 180, "Record count")
    ids = set()
    page.set_default_timeout(2300)
    check(
        page.locator("#link").get_attribute("href") == "#answer/01/modernism-0",
        "Start with Ruth",
    )
    for which in ("#attention", "#mlp", "#attention", "#mlp"):
        page.locator(which).click()
        arm = page.locator("#choices tr[aria-current=true] th").inner_text()
        expected = ("Original", "Attention", "Feed-forward", "Full")[
            page.locator("#attention").is_checked()
            + 2 * page.locator("#mlp").is_checked()
        ]
        check(arm == expected, "Switch selection")
    page.locator("#prev").click()
    check(page.locator("#link").get_attribute("href") == "#answer/00/bells-0", "Back")
    page.locator("#next").click()
    check(
        page.locator("#link").get_attribute("href") == "#answer/01/modernism-0", "Next"
    )
    for summary in page.locator("summary").all():
        summary.click()
    # Read every DOM result in the six filters. No hidden JavaScript data used here.
    visible = page.evaluate("""() => {
      const group=document.querySelector('#group'), out=[];
      for(const o of group.options){
        group.value=o.value; group.dispatchEvent(new Event('change'));
        const first=document.getElementById('link').hash;
        do {
          const id=document.getElementById('link').hash.slice(8);
          out.push([id,document.getElementById('prompt').textContent,
            Array.from(document.querySelectorAll('#choices tbody tr'),t=>t.cells[1].textContent),
            Array.from(document.querySelectorAll('#scores tbody tr'),t=>[...t.cells].slice(1).map(c=>Number(c.textContent))),
            document.documentElement.scrollWidth>innerWidth,o.value]);
          document.getElementById('next').click();
          if(out.length>180)throw Error('Cycle failed');
        }while(document.getElementById('link').hash!==first);
      }
      return out;
    }""")
    for key, prompt, replies, logits, overflow, group in visible:
        check(key in rows and key not in ids, "Missing or repeated question " + key)
        ids.add(key)
        item = rows[key]
        check(not overflow, "Overflow " + key)
        check(prompt == item["prompt"], "Prompt " + key)
        check(replies == [item[a]["text"] for a in ARMS], "Replies " + key)
        check(logits == [item[a]["logits"] for a in ARMS], "Scores " + key)
        effect = "fresh" if item["panel"] == "fresh" else item["effect"]
        if effect == "miss" and replies[0] != replies[3]:
            effect = "changed"
        check(group == effect, "Wrong filter " + key)
    check(ids == rows.keys(), "Coverage")
    page.goto(root + "#answer/00/bells-0")
    page.wait_for_function(
        "document.querySelector('#prompt').textContent.includes('What did Eve decide?')"
    )
    check(
        page.locator("a[download]").get_attribute("href") == "diptych.zip", "Kit link"
    )
    page.goto(root + "#answer/01/modernism-0/attention")
    page.wait_for_function(
        """document.querySelector('#choices tr[aria-current=true] th').textContent==='Attention'"""
    )
    check(
        page.locator("#link").get_attribute("href")
        == "#answer/01/modernism-0/attention",
        "Deep link to component",
    )
    check(
        page.locator("#attention").is_checked()
        and not page.locator("#mlp").is_checked(),
        "Deep link to switches",
    )
    page.close()
    check(not errors, str(errors))
    print(width, len(ids), "prompts and all four replies verified offline")


if __name__ == "__main__":
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 1100):
            exercise(browser, Path(sys.argv[1]) if len(sys.argv) > 1 else HERE, width)
        browser.close()
