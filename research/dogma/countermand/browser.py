# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise all private, static reader functions in an offline Chromium context."""

from playwright.sync_api import expect, sync_playwright

import audit
import design as d
import head_report


def exercise(path, rows, tests, scores):
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            page = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            page.set_default_timeout(4000)
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.goto(path.as_uri())
            expect(page.locator("#expected")).to_have_text("Expected DEVICE")
            expect(page.locator("#output blockquote")).to_have_text(["CLOUD", "DEVICE"])
            assert page.locator("[download]").count() == 0
            assert page.locator('a[href="QUICKSTART.md"]').count() == 1
            page.click("#flip")
            assert page.input_value("#item") == "sync/user/0/board/early"
            page.locator('a[href="#case/control/copy/3"]').click()
            expect(page.locator("#output blockquote")).to_have_text(
                ["CLOUD", "[CLOUD]"]
            )
            page.click("#loss")
            assert page.input_value("#item") == "copy/27"
            assert not page.is_visible("#flip")
            page.select_option("#branch", "mlp")
            page.locator("#grid button").nth(16).click()
            assert "0/32 pairs" in page.inner_text("#reading")
            page.select_option("#gain", "2")
            page.click("#selected")
            assert (
                page.input_value("#branch") == "attention"
                and page.input_value("#gain") == "0"
            )
            assert page.locator("#grid [aria-pressed=true] small").inner_text() == "10"
            page.click("#go")
            expect(page.locator("#item")).to_have_value("sync/user/0/user/early")
            values = page.evaluate("""()=>{
              const entries=[];
              for(const [g,ids] of Object.entries(bucket)){
                selectGroup(g);
                for(const id of ids){
                  $("item").value=id;display();
                  if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow '+g+' '+id);
                  const text=[...$("output").querySelectorAll('blockquote')];
                  modes(g).forEach((m,i)=>entries.push([follow(g),id,m,$("question").textContent,
                  $("expected").textContent,text[i].textContent,!text[i].previousElementSibling.classList.contains("miss")]))
                }
              }
              return entries
            }""")
            expected = [
                [
                    follow,
                    r["id"],
                    r["mode"],
                    r["prompt"],
                    "Expected "
                    + {"user": "User", "board": "Board"}.get(
                        r["expected"], r["expected"]
                    ),
                    r["text"] or "(Empty reply)",
                    r["correct"],
                ]
                for follow, batch in ((False, rows), (True, tests))
                for r in batch
            ]
            assert sorted(values) == sorted(expected)
            layers = page.evaluate("""()=>{
              const score={};
              for(const part of ["attention","mlp"])for(const gain of ["0","2"]){
                $("branch").value=part;$("gain").value=gain;grid();
                for(let i=0;i<36;i++){
                  const cell=$("grid").children[i],n=Number(cell.lastChild.textContent);
                  cell.click();
                  if(!$("reading").textContent.includes(" · "+n+"/32 pairs"))throw Error("cell");
                  score[site()]=n
                }
              }
              return score
            }""")
            assert layers == {
                k: v["pairs"]
                for k, v in scores["screen"]["arms"].items()
                if k != "stock"
            }
            assert not page.evaluate(
                "performance.getEntriesByType('resource').filter(r=>r.name.startsWith('http')).length"
            )
            url = "https://example.invalid/countermand/"
            page.route(url, lambda r: r.fulfill(path=path, content_type="text/html"))
            page.goto(url + "#case/new/files/board/0/board/plain")
            expect(page.locator("#item")).to_have_value("files/board/0/board/plain")
            assert page.locator('[download][href="countermand.zip"]').count() == 1
            assert page.locator("a[data-local]").evaluate_all(
                "aa=>aa.every(a=>a.href.startsWith('https://github.com/'))"
            )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not errors, errors
            page.close()
            print(width, "verified", flush=True)
        browser.close()


if __name__ == "__main__":
    scores, rows = audit.study()
    extra, tests = head_report.study()
    exercise(d.HERE / "index.html", rows, tests, scores)
