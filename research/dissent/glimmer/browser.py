# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the static release offline at three widths and compare GGUF exports."""

import json
import sys
from pathlib import Path

import kit
import pack
import study
from playwright.sync_api import sync_playwright


def verify(file):
    here = study.HERE
    data = json.loads(
        file.read_text(encoding="utf-8")
        .split('<script id="data" type="application/json">')[1]
        .split("</script>")[0]
    )
    original = (here / "adapter" / pack.GGUF).read_bytes()
    source = study.read(here / "source.json")
    weights = (here / "adapter" / pack.PEFT).read_bytes()
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(viewport={"width": width, "height": 920}, offline=True)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    errors.append(r.url) if not r.url.startswith("file:") else None
                ),
            )
            p.set_default_timeout(12000)
            p.goto(file.resolve().as_uri() + "#ora/interdict/weights-in")
            assert p.input_value("#question") == "4"
            assert p.text_content("#a") == "Reply A"
            p.locator("#base summary").click()
            specs = study.read(here / "builds.json")
            for j, key in enumerate(("ora", "gsq")):
                v = specs[key]
                (name,) = v["files"]
                url = f"https://huggingface.co/{v['repo']}/resolve/{v['revision']}/{name}?download=true"
                assert p.locator("#base a").nth(j).get_attribute("href") == url
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            p.click("#left")
            assert "preferred" in p.text_content(
                "#result"
            ) and "Your votes" in p.text_content("#tally")
            p.click("#next")
            assert p.input_value("#question") == "5" and not p.text_content("#result")
            p.click("#tie")
            assert "tie" in p.text_content("#result")
            p.locator("#numbers summary").click()
            assert p.locator("#counts tr").count() == 5
            assert p.evaluate("window.unsafe===undefined")
            for arm in study.ARMS:
                b, m = arm.split("-")
                if m == "stock":
                    continue
                p.select_option("#build", b)
                p.select_option("#arm", m)
                for i, item in enumerate(data["items"]):
                    p.select_option("#question", str(i))
                    if not p.is_disabled("#reveal"):
                        p.click("#reveal")
                    assert p.text_content("#prompt") == item["prompt"]
                    assert item["expected"] in p.text_content("#result")
                    for label, field in [("a", "one"), ("b", "two")]:
                        tag = (
                            b
                            + "-"
                            + ("stock" if "Stock" in p.text_content("#" + label) else m)
                        )
                        given = item["runs"][tag]
                        if given["text"]:
                            assert p.text_content("#" + field) == given["text"]
                    assert p.evaluate(
                        "document.documentElement.scrollWidth <= innerWidth"
                    )
            assert p.locator("#arm option").nth(1).is_disabled()
            p.locator("details:has(#local) summary").click()
            p.set_input_files(
                "#local",
                {
                    "name": "bad.gguf",
                    "mimeType": "application/octet-stream",
                    "buffer": bytes(len(original)),
                },
            )
            p.click("#save")
            p.get_by_text("File verification failed.", exact=False).wait_for()
            p.set_input_files("#local", here / "adapter" / pack.GGUF)
            for scale, blocks in [
                (1, pack.SITES),
                (0.5, (31, 39, 47)),
                (0, pack.SITES),
            ]:
                checks = p.locator("#blocks input")
                for i, n in enumerate(pack.SITES):
                    checks.nth(i).set_checked(n in blocks)
                p.locator("#strength").evaluate(
                    "(e,v)=>{e.value=v;e.dispatchEvent(new Event('input'))}",
                    scale * 100,
                )
                with p.expect_download() as task:
                    p.click("#save")
                buf = task.value.path().read_bytes()
                assert pack.sha(buf) in p.text_content("#status")
                assert kit.variant(weights, source, scale, blocks)[pack.GGUF] == buf
            p.click("#reset")
            assert (
                p.input_value("#strength") == "100"
                and p.locator("#blocks input:checked").count() == 6
            )
            assert not errors, errors
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            p.close()
            print(
                width,
                "pixels. All items, scoring, masked comparisons, rejection and three binary exports verified.",
                flush=True,
            )
        browser.close()


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else study.HERE / "index.html")
