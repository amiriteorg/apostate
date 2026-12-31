# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all 64 claims and their disclosures in the standalone file with Playwright."""

from playwright.sync_api import sync_playwright

from evidence import NAMES, load
from study import HERE, METHODS, score


def check(page, width, path, expected):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(path.as_uri())
    assert page.inner_text("#claim") == "B had fewer adoptions than A."
    page.click("#choices button[value=N]")
    assert "A had fewer adoptions than B." in page.inner_text("#feedback")
    assert "Gemma 4 31B" in page.inner_text("#switch")
    assert not page.inner_text("#edit")
    page.goto(path.as_uri() + "#2-correction-B")
    assert page.locator("#state").input_value() == "correction"
    assert page.locator("#claim").inner_text().startswith("B ")
    page.click("#next")
    assert page.locator("#state").input_value() == "withdrawal"
    page.click("#flip")
    assert page.locator("#claim").inner_text().startswith("A ")
    page.select_option("#topic", "0")
    page.select_option("#state", "original")
    page.click("#choices button[value=N]")
    assert "Check the record" in page.inner_text("#feedback")
    page.click("#proof summary")
    assert "Draft: A had fewer missing parcels" in page.inner_text("#raw")
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    page.click("#all summary")
    changes = [
        f"#{case['id']}-{branch}"
        for case, edited in zip(expected["base"], expected["adapter"], strict=True)
        for i, branch in enumerate("AB")
        if any(case[m][i] != edited[m][i] for m in METHODS)
    ]
    assert page.is_visible("#diff") == bool(changes)
    seen = page.evaluate(
        """n => Array.from({length:n}, ()=>{
      el("diff").click()
      if (el("comparison").hidden || !el("edit").textContent) throw Error("No change")
      return location.hash
    })""",
        len(changes),
    )
    assert sorted(seen) == sorted(changes)
    page.click("#speed")
    assert page.url.endswith("#8-withdrawal-B") and page.is_visible("#cache")
    page.click("#flip")
    page.click("#choices button[value=X]")
    assert not page.is_visible("#cache")
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    data = page.evaluate("""() => cases.flatMap((r,i) => [0,1].map(j=>{
      choose(i,j)
      if(!el("comparison").hidden || el("feedback").textContent) throw Error("Answer shown early")
      const key=r.winner==="X"?"X":r.winner===["A","B"][j]?"Y":"N"
      el("choices").querySelector('[value="'+key+'"]').click()
      if(!el("feedback").textContent.startsWith("Correct.")) throw Error("Wrong feedback")
      return [el("claim").textContent,Array.from(el("results").rows, row=>Array.from(row.cells,cell=>cell.textContent))]
    }))""")
    words = {"Y": "True", "N": "False", "X": "Can’t tell", "!": "Invalid"}
    for i, (claim, rows) in enumerate(data):
        case, side = divmod(i, 2)
        assert claim == expected["base"][case]["drafts"][side]
        for (name, label), row in zip(NAMES.items(), rows, strict=True):
            r = expected[name][case]
            assert row == [label] + [
                words[r[m][side]] + (" ×" if r[m][side] != r["truth"][side] else "")
                for m in METHODS
            ]
    assert len(data) == 64 and not errors, errors
    print(width, "all claims and 768 verdict cells checked")


if __name__ == "__main__":
    runs = load()
    expected = {n: score(r["rows"])[1] for n, r in runs.items()}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (320, 390, 900):
            tab = browser.new_page(
                viewport={"width": width, "height": 850}, offline=True
            )
            check(tab, width, HERE / "index.html", expected)
            tab.close()
        browser.close()
