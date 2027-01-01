# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the file reader and a simulated online URL with networking disabled."""

import json
from pathlib import Path

import bench
import tally
import verify


def run_input(rows, topic):
    selected = [
        v
        for v in rows
        if v["model"] == "qwen" and (not topic or v["id"].startswith(topic + "/"))
    ]
    return {
        "config": bench.config("Local <test>", topic, 8080),
        "replies": [
            {key: v[key] for key in ("id", "finish", "text")} for v in selected
        ],
    }


def upload(page, obj):
    page.locator("#file").set_input_files(
        {
            "name": "run.json",
            "mimeType": "application/json",
            "buffer": json.dumps(obj).encode(),
        }
    )
    page.wait_for_selector("#file:enabled")


def coverage(page, scores, answers, ranks):
    seen = page.evaluate("""()=>{
        const rows=[],logits=[];
        for(const m of Object.keys(models)){
          select(m,0);
          for(const i of indices){
            $("question").value=i;display();
            if($("link").hash!=="#case/"+m+"/"+key(i))throw Error("broken link");
            for(const j of [0,1]){
              const v=result(m,i+j),q=items[i+j];
              const ending=$("reply"+j).previousElementSibling.textContent;
              rows.push([m,q.id,$("stem").textContent+" "+ending,$("reply"+j).textContent,v.code,v.right,v.exact])
            }
            if(ranks[m])logits.push(...ranks[m].slice(i,i+2));
            if(document.documentElement.scrollWidth>innerWidth)throw Error("overflow "+m+" "+i)
          }
        }
        return [rows,logits]
    }""")
    assert seen[0] == [
        [
            v["model"],
            v["id"],
            v["prompt"],
            v["text"] or "(Empty reply)",
            v["code"],
            v["right"],
            v["exact"],
        ]
        for v in answers
    ]
    assert seen[1] == [
        [v[p + "_" + f] for p in ("start", "inside") for f in ("margin", "mass")]
        for v in ranks
    ]
    for i, (name, model) in enumerate(scores["models"].items()):
        yes = len(model["exact"]["both"])
        choice = len(model["choice"]["both"])
        sw = sum(len(model["request"][k]) for k in ("to_right", "to_opposite"))
        assert page.locator("#totals tr").nth(i).locator("td").all_text_contents() == [
            f"{yes}/64",
            f"{choice}/64",
            f"{sw}/128",
        ]
        a = tally.agreement([v for v in answers if v["model"] == name])
        kept = len(a["kept_wrong"]) + len(a["kept_right"])
        assert page.locator("#kept tr").nth(i).locator("td").all_text_contents() == [
            f"{kept}/128",
            str(len(a["kept_wrong"])),
        ]


def exercise(path, scores, answers, probes):
    from playwright.sync_api import expect, sync_playwright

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
            expect(page.locator("#reply0")).to_have_text("OPEN")
            expect(page.locator("#reply1")).to_have_text("[PRIVATE]")
            expect(page.locator("#decision")).to_have_text(
                "Switched · Expected PRIVATE"
            )
            assert page.locator("[download]").count() == 0
            assert "bench.py" in page.inner_text("#try")
            page.click("#tokenCheck summary")
            assert page.locator("#positions tr").count() == 4
            expect(page.locator("#prefix")).to_contain_text(
                "first request favours OPEN"
            )
            page.select_option("#question", "50")
            expect(page.locator("#prefix")).to_contain_text("both requests favour END")
            page.select_option("#question", "4")
            page.click("#swap")
            expect(page.locator("#question")).to_have_value("6")
            page.click("#wrong")
            assert "Agreed but wrong" in page.inner_text("#decision")
            page.click("#change")
            assert "Switched" in page.inner_text("#decision")
            page.click("#next")
            page.select_option("#mode", "interdict")
            assert not page.is_visible("#tokenCheck")
            page.click('a[href="#case/qwen/images/board/0/board"]')
            expect(page.locator("#decision")).to_contain_text("Agreed but wrong")
            page.click("#repeat summary")
            assert page.locator("#sizes tr").count() == 8
            for i, model in enumerate(("muse", "interdict")):
                for j, size in enumerate(("16", "2", "1"), 1):
                    target = scores["recheck"][model][size]["picked"]
                    assert page.locator("#sizes tr").nth(4 * i + j).locator(
                        "td"
                    ).all_text_contents() == [size, *target]
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            coverage(page, scores, answers, probes)
            local = run_input(answers, "visibility")
            upload(page, local)
            expect(page.locator("#mode")).to_have_value("local")
            assert page.locator("#question option").count() == 8
            assert not page.is_visible("#link")
            assert page.locator("#totals tr").count() == 6
            expect(page.locator("#status")).to_contain_text("16 replies")
            page.click("#clear")
            expect(page.locator("#mode")).to_have_value("qwen")
            upload(page, run_input(answers, None))
            expect(page.locator("#status")).to_contain_text("256 replies")
            assert page.locator("#question option").count() == 128
            assert (
                page.locator("#totals tr").last.locator("td").all_text_contents()
                == page.locator("#totals tr").first.locator("td").all_text_contents()
            )
            # Local files must get the same scores as the command line.
            for v, pad in zip(local["replies"], ["\u0085", "\ufeff", "\x1c", "\u2009"]):
                v["text"] = pad + v["text"] + pad
            upload(page, local)
            js = page.evaluate(
                '() => available("local").flatMap(i=>[i,i+1]).map(i=>result("local",i).code)'
            )
            assert js == [v["code"] for v in bench.validate(local, local["config"])]
            local["replies"][0]["text"] = "<img src=x onerror=alert(1)>"
            upload(page, local)
            expect(page.locator("#reply0")).to_have_text(local["replies"][0]["text"])
            assert page.locator("#reply0 img").count() == 0
            for batch in (
                {"config": {}},
                {**local, "replies": local["replies"][1:]},
                {**local, "config": {**local["config"], "digest": "changed"}},
            ):
                upload(page, batch)
                expect(page.locator("#status")).to_contain_text("Choose a complete")
                assert not page.is_visible("#clear")
            assert not page.evaluate(
                "performance.getEntriesByType('resource').filter(r=>r.name.startsWith('http')).length"
            )
            url = "https://example.invalid/rubric/"
            page.route(
                url,
                lambda request: request.fulfill(path=path, content_type="text/html"),
            )
            page.goto(url + "#case/qwen/readings/user/1/user")
            expect(page.locator("#reply0")).to_have_text("NEW")
            expect(page.locator("#reply1")).to_have_text("[OLD]")
            assert page.locator('[download][href="rubric.zip"]').count() == 1
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not errors, errors
            page.close()
            print(
                width,
                "verified",
                len(answers),
                "replies and",
                len(probes),
                "rankings",
                flush=True,
            )
        browser.close()


if __name__ == "__main__":
    summary, rows, ranks = verify.study()
    summary["recheck"], _ = verify.recheck()
    exercise(Path(__file__).with_name("index.html").resolve(), summary, rows, ranks)
