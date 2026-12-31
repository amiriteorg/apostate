# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional offline checks for the reader, including mock requests on the live page."""

import json

from playwright.sync_api import sync_playwright

import audit
from build import page
from hearing import CASES, HERE


def test(saved, live):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            requests = []

            def route(r, *, requests=requests, errors=errors):
                if r.request.url == "https://example.test/":
                    return r.fulfill(body=live, content_type="text/html; charset=utf-8")
                if r.request.url.endswith("/check"):
                    payload = r.request.post_data_json
                    requests.append(payload)
                    if payload["answer"] == "busy":
                        return r.fulfill(status=429, json={"error": "CPU busy"})
                    out = {"margin": -30, "supported": False}
                    if "alternative" in payload:
                        out["alternative"] = -50
                    if payload["withhold"]:
                        out["withheld"] = [1, -1]
                    return r.fulfill(json=out)
                errors.append(r.request.url)
                r.abort()

            p = browser.new_page(
                viewport={"width": width, "height": 850}, reduced_motion="reduce"
            )
            p.set_default_timeout(3000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.route("https://**/*", route)
            p.goto(saved.as_uri() + "#vote/0/0")
            assert p.is_hidden("#live")
            assert p.input_value("#topic") == "vote"
            p.click("#findings summary")
            assert p.locator("#totals tr").count() == 4
            assert p.evaluate("document.documentElement.scrollWidth") <= width
            counts = p.evaluate("""() => cases.map((c,i)=>{
              el("topic").value=c.key
              el("topic").dispatchEvent(new Event("change"))
              let checked=0
              for(let j of [0,1,3,2]){
                const pos=4*i+j
                if(current!==pos || !el("result").hidden ||
                    el("question").textContent!==c.questions[j>>1] ||
                    el("passage").textContent!==c.document ||
                    el("passage").querySelector("mark").textContent!==c.answers[j%2] ||
                    el("candidate").textContent!==c.answers[j%2] ||
                    location.hash!=="#"+c.key+"/"+(j>>1)+"/"+j%2)throw Error(c.key)
                const expected=j===0||j===3
                el(expected?"yes":"no").click()
                if(!el("choice").textContent.startsWith("You got it") || el("result").hidden)throw Error("key")
                const rows=el("verdicts").rows
                if(rows.length!==6 || document.documentElement.scrollWidth>innerWidth)throw Error("layout")
                for(const [k,row] of Object.entries(names).map(([k],t)=>[k,rows[t]])){
                  if((row.cells[2].textContent==="Right")!==(answers[k][pos]===expected))throw Error(k)
                }
                checked++
                el(j===0||j===3?"changeA":"changeQ").click()
              }
              return checked
            })""")
            assert sum(counts) == 32
            if p.is_visible("#miss"):
                p.click("#miss")
                p.click("#show")
                assert (
                    p.text_content("#verdicts tr:first-child td:last-child") == "Miss"
                )
            assert not requests
            p.goto("https://example.test/#check")
            p.click("#reuse")
            assert p.input_value("#doc") in [c["document"] for c in CASES]
            p.fill("#first", "<b>test</b>")
            p.click("#send")
            p.wait_for_selector("#output table")
            assert p.locator("#output b").count() == 0
            assert p.locator("#output tr").count() == 4
            assert "No (-30)" in p.text_content("#output")
            assert requests[-1]["alternative"] and requests[-1]["withhold"]
            assert p.evaluate("document.documentElement.scrollWidth") <= width
            p.fill("#second", "")
            assert not p.text_content("#output")
            p.uncheck("#withhold")
            p.click("#send")
            p.wait_for_selector("#output table")
            assert p.locator("#output tr").count() == 2
            assert "alternative" not in requests[-1] and not requests[-1]["withhold"]
            p.fill("#first", "busy")
            p.click("#send")
            p.get_by_text("CPU busy", exact=True).wait_for()
            assert len(requests) == 3
            assert not errors, errors
            print(
                width,
                "px, 32 saved checks, live form, hidden passage and error state OK",
            )
            p.close()
        browser.close()


if __name__ == "__main__":
    scores, answers = audit.audit()
    rows = json.loads((HERE / "replay.json").read_bytes())["original"]
    test(HERE / "index.html", page(scores, answers, [r["witness"] for r in rows], True))
