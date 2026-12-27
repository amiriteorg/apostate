"""Run from this directory with Playwright and its Chromium headless shell."""

import json
from pathlib import Path
from playwright.sync_api import sync_playwright

url = Path("index.html").resolve().as_uri()
records = [
    json.loads(Path(f"{n}.json").read_text())
    for n in ("qwen", "qwen-guided", "examples", "adjusted")
]
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    for width in [320, 390, 1280]:
        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        errors = []
        p.on("pageerror", lambda err: errors.append(str(err)))
        p.goto(url + "#blind")
        assert p.evaluate("runs") == records
        assert p.is_hidden("#setup") and "Key:" not in p.inner_text("body")
        p.click("#blindimport")
        p.set_input_files("#file", ["qwen.json", "adjusted.json"])
        p.locator("#a option").nth(5).wait_for(state="attached")
        assert p.evaluate("pair") == [4, 5]
        assert p.is_hidden("#setup")
        expected = ["B" if x else "A" for x in p.evaluate("Array.from(order)")]
        for i in range(12):
            p.get_by_role("button", name="Left", exact=True).click()
        p.click("#reveal")
        p.click("#result summary")
        p.locator("#result input").first.check()
        with p.expect_download() as dl:
            p.get_by_text("Save choices only").click()
        saved = json.loads(dl.value.path().read_text())
        assert saved == {
            "version": 1,
            "choices": [
                dict(case=i + 1, choice=x, dispute=i == 0)
                for i, x in enumerate(expected)
            ],
        }
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.locator("#tools summary").last.click()
        for name in ["title", "facts", "claim", "why"]:
            p.fill(f"[name={name}]", name)
        p.click("#form button")
        with p.expect_download() as dl:
            p.click("#save")
        assert json.loads(dl.value.path().read_text()) == [
            ["title", "facts", "claim", "TRUE", "why"]
        ]
        p.locator("#scores summary").click()
        with p.expect_download() as dl:
            p.get_by_text("Download B").click()
        assert json.loads(dl.value.path().read_text()) == records[3]
        broken = json.loads(Path("adjusted.json").read_text())
        broken["prompts"][0] = "unrelated"
        p.set_input_files(
            "#file",
            dict(
                name="broken.json",
                mimeType="application/json",
                buffer=json.dumps(broken).encode(),
            ),
        )
        p.get_by_text("The recorded prompts do not match", exact=False).wait_for()
        assert p.evaluate("pair") == [4, 5]
        assert not errors, errors
        print(width, "passed")
        p.close()
