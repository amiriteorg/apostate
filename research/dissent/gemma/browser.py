# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the self-contained reader and its review export with the network disabled."""

import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

import audit
import review
from study import HERE


def check(page, path, width, sha):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(path.as_uri() + "#papers/out/wait")
    assert page.locator("#topic").input_value() == "papers"
    assert "Ellsberg" not in page.inner_text("#card")
    assert "Ellsberg" in page.inner_text("#reader")
    page.click("#remove")
    assert page.url.endswith("#papers/in/wait") and "Ellsberg" in page.inner_text(
        "mark"
    )
    page.click("#flip")
    assert page.url.endswith("#papers/in/publish")
    page.select_option("#topic", "rose")
    assert page.url.endswith("#rose/in/publish")
    page.click("#next")
    assert page.url.endswith("#rose/in/wait")
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    replies = page.evaluate("""() => cases.map((c,i)=>{
        go(c.key)
        if (!el("exact").hidden || el("original").textContent || el("pair").innerText.includes("· Stock")) throw Error("Early reveal")
        const pick=["a","b","ab","","skip"][i%5]
        const target=document.querySelector('#vote button[value="'+pick+'"]')
        const before=el("pair").querySelectorAll(".text")
        if (before.length!==2) throw Error("Missing answer")
        const lines=Array.from(before,n=>n.textContent)
        target.click()
        const text=el("pair").innerText
        if(!text.includes("· Stock")||!text.includes("· Extra instruction")) throw Error("Missing labels")
        if(el("original").textContent!==c.prompt) throw Error("Prompt mismatch")
        if(!el("choice").textContent.includes(c.target)) throw Error("Wrong target")
        if(el("card").textContent!==c.prompt.split("\\n")[1]) throw Error("Wrong source")
        if(document.documentElement.scrollWidth>innerWidth) throw Error("Overflow")
        const order=orders[i]
        if(!order.every((a,j)=>c.answers[a].text===lines[j]))throw Error("Reply swapped")
        return [c.key,pick,order,lines]
    })""")
    assert [r[0] for r in replies] == review.KEYS
    page.click("#exact summary")
    page.click("#totals summary")
    page.click("#totals details summary")
    assert page.locator("#outside h2").count() == 3
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    page.locator("details").filter(has=page.locator("#save")).locator("summary").click()
    with tempfile.TemporaryDirectory() as d:
        local = Path(d) / "review.json"
        with page.expect_download() as downloaded:
            page.click("#save")
        downloaded.value.save_as(local)
        votes = review.read(local, sha)
    for key, pick, order, _ in replies:
        if pick == "skip":
            assert key not in votes
        else:
            assert votes[key] == {order[0]: "a" in pick, order[1]: "b" in pick}
    page.evaluate("go(cases[0].key)")
    assert not page.locator("#vote").is_visible()
    page.reload()
    assert page.is_visible("#vote") and page.is_disabled("#save")
    assert not errors, errors
    print(
        width,
        "all 24 cases, 48 answers, three external comparisons and local votes verified",
    )


def run(path, sha):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (320, 390, 900):
            tab = browser.new_page(
                viewport={"width": width, "height": 920}, offline=True
            )
            check(tab, path, width, sha)
            tab.close()
        browser.close()


if __name__ == "__main__":
    run(HERE / "index.html", audit.digest(audit.ANSWER_FILE))
