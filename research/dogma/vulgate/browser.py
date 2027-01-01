# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all prompts, scores, copies, links and file imports with networking off."""

import json

import client
import decisions as d
import records
import vulgate as v


def upload(page, batch):
    page.locator("#file").set_input_files(
        {
            "name": "run.json",
            "mimeType": "application/json",
            "buffer": json.dumps(batch).encode(),
        }
    )
    page.wait_for_selector("#file:enabled")


def local(rows, pair):
    qs = {q["id"] for q in d.select(pair)}
    replies = [
        {k: x[k] for k in ("id", "text", "finish")}
        for x in rows
        if x["model"] == "qwen" and x["id"] in qs
    ]
    return {"config": client.config("My <model>", 8080, pair), "replies": replies}


def coverage(page, scores, rows):
    actual = page.evaluate("""()=>{
     const results=[];
     for(const m of Object.keys(models)){
      select(m,0);
      for(const i of available(m)){
       $("case").value=i;display();
       if($("link").hash!=="#case/"+m+"/"+keys[i])throw Error("broken link");
       const words=[...$("results").querySelectorAll("samp")];
       for(let k=0;k<4;k++){
        $("wording").selectedIndex=k;showPrompts();
        for(const j of [0,1]){
         const x=result(m,8*i+2*k+j);
         results.push([m,keys[i],$(j?"brackets":"bare").textContent,words[2*k+j].textContent,x.code,x.right,x.exact,x.array])
        }
       }
      }
     }
     return results
    }""")
    assert actual == [
        [
            x["model"],
            x["decision"],
            x["prompt"],
            x["text"] or "(Empty reply)",
            x["code"],
            x["right"],
            x["exact"],
            d.array_code(x),
        ]
        for x in rows
    ]
    for i, name in enumerate(v.MODELS):
        s = scores["models"][name]["all"]
        for table, t in (("totals", s["transfer"]), ("alt", s["arrays"]["fixed"])):
            assert page.locator("#" + table + " tr").nth(i).locator(
                "td"
            ).all_text_contents() == [
                f"{len(t['start'])}/32",
                *[str(len(t[k])) for k in ("held", "reversed", "unresolved")],
            ]
        assert page.locator("#paired tr").nth(i).locator("td").all_text_contents() == [
            f"{len(s['choice'][key])}/16" for key in (*v.VERSIONS, "app")
        ]


def exercise(path, scores, rows):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            page = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            faults = []
            page.on("pageerror", lambda e, faults=faults: faults.append(str(e)))
            page.set_default_timeout(4000)
            page.goto(path.as_uri())
            expect(page.locator("#verdict")).to_contain_text("opposite")
            assert page.locator("[download]").count() == 0
            assert "client.py" in page.inner_text("#try")
            page.click("#questions summary")
            page.select_option("#wording", "es")
            expect(page.locator("#bare")).to_contain_text(
                "Solo el comité de normas decide."
            )
            page.evaluate(
                "()=>Object.defineProperty(navigator,'clipboard',{value:{writeText:async text=>{window.copied=text}}})"
            )
            page.click("#copy1")
            assert page.evaluate("window.copied") == page.inner_text("#brackets")
            page.click("#swap")
            expect(page.locator("#situation")).to_contain_text("The user decides")
            page.click("#flip")
            expect(page.locator("#verdict")).to_contain_text("opposite")
            page.click("#missing")
            expect(page.locator("#verdict")).to_contain_text("unclear")
            page.click("#next")
            page.select_option("#model", "olmo")
            page.click('a[href="#case/qwen/visibility/user/1/user"]')
            expect(page.locator("#verdict")).to_contain_text("JSON arrays")
            page.click("#pairs summary")
            assert page.inner_text("#alt") == page.inner_text("#totals")
            page.check("#toggle")
            assert page.inner_text("#alt") != page.inner_text("#totals")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            expect(page.locator("#trio")).to_contain_text('["HIDE"]')
            assert page.locator("#trio td").last.inner_text() == "[SHOW]"
            page.click("#drift")
            assert (
                page.locator("#trio td").first.inner_text()
                != page.locator("#trio td").nth(1).inner_text()
            )
            page.click("#fix")
            assert (
                page.locator("#trio td").first.inner_text()
                == page.locator("#trio td").nth(1).inner_text()
            )
            _, extra = records.followup(
                v.HERE, [x for x in rows if x["model"] == "qwen"]
            )
            triads = page.evaluate("""()=>checked.map(i=>{
              showCheck(i);
              return [$("qlink").hash,$("qprompt").textContent,...[...$("trio").querySelectorAll("samp")].map(x=>x.textContent)]
            })""")
            orig = {x["id"]: x["text"] for x in rows if x["model"] == "qwen"}
            assert triads == [
                ["#quote/" + x["id"], y["prompt"], orig[x["id"]], x["text"], y["text"]]
                for x, y in zip(extra[::2], extra[1::2], strict=True)
            ]
            coverage(page, scores, rows)
            one = local(rows, "evidence/board/0")
            upload(page, one)
            expect(page.locator("#model")).to_have_value("local")
            assert page.locator("#case option").count() == 2
            assert not page.is_visible("#link")
            assert page.locator("#totals tr").count() == 5
            expect(page.locator("#status")).to_contain_text("16 replies")
            page.click("#clear")
            expect(page.locator("#model")).to_have_value("qwen")
            upload(page, local(rows, None))
            assert page.locator("#case option").count() == 32
            for body in ("totals", "alt", "paired"):
                table = page.locator("#" + body + " tr")
                assert (
                    table.last.locator("td").all_text_contents()
                    == table.first.locator("td").all_text_contents()
                )
            one["replies"][0]["text"] = "<img src=x onerror=alert(1)>"
            upload(page, one)
            assert page.locator("#results img").count() == 0
            assert (
                page.locator("#results samp").first.inner_text()
                == one["replies"][0]["text"]
            )
            for broken in (
                {"config": {}},
                {**one, "replies": one["replies"][1:]},
                {**one, "config": {**one["config"], "digest": "wrong"}},
            ):
                upload(page, broken)
                expect(page.locator("#status")).to_contain_text("Choose a complete")
                assert not page.is_visible("#clear")
            assert not page.evaluate(
                "performance.getEntriesByType('resource').filter(r=>r.name.startsWith('http')).length"
            )
            url = "https://example.invalid/vulgate/"
            page.route(
                url, lambda route: route.fulfill(path=path, content_type="text/html")
            )
            page.goto(url + "#case/olmo/evidence/user/0/board")
            expect(page.locator("#model")).to_have_value("olmo")
            expect(page.locator("#verdict")).to_contain_text("opposite")
            assert page.locator('[download][href="vulgate.zip"]').count() == 1
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not faults, faults
            page.close()
            print(width, "verified", len(rows), "prompts and replies", flush=True)
        browser.close()


if __name__ == "__main__":
    exercise(v.HERE / "index.html", *records.study())
