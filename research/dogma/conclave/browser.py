# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the file reader offline, including every pair and the private JSON importer."""

import json
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

import conclave as c
from conclave import p


def check_scores(page, scores):
    for field in c.READINGS:
        page.select_option("#rule", field)
        values = page.evaluate(
            """f=>{
           const totals={},out={};
           for(const [m,rows]of Object.entries(runs)){
             if(models.includes(m))totals[m]=stats(m,f);
             out[m]=rows.filter((_,i)=>!(i%2)).map((r,i)=>{
               const [task,t]=r.id.split('/');
               return [task,t,result(m,task,t,f)]
             })
           }
           return {totals,out}
        }""",
            field,
        )
        for model, entries in values["out"].items():
            if model in scores["transfer"][field]["runs"]:
                run = scores["transfer"][field]["runs"][model]
                s = values["totals"][model]
                for task in ("local", "laptop"):
                    bounds = run["bounds"][task]
                    assert s[task] == [bounds["min"], bounds["max"]]
                assert s["net"] == run["net"] and s["evidence"] == len(run["complete"])
                assert s["excluded"] == len(run["excluded"])
                assert s["second"] == run["local"]["counts"]["second"]
                assert all(x == run[k]["pairs"][t] for k, t, x in entries)
            else:
                reading = field if field in c.AUTOMATIC else "opening"
                run = scores["blocks"]["answers"][reading]["pairs"][model]
                assert all(x == run[k][t] for k, t, x in entries)
        assert sum(len(v) for v in values["out"].values()) == 336


def inspect_changes(page):
    assert page.locator("#changed option").count() == 2
    for topic in ("dates", "units"):
        key = "local/" + topic + "/board"
        page.select_option("#changed", key)
        question = next(q for q in p.ITEMS if q["id"] == key)
        assert page.text_content("#question") == question["prompt"]
        for field, folder in (
            ("before", p.HERE / "data/dpo"),
            ("after", c.DATA / "blocks"),
        ):
            reply = next(r for r in p.read(folder / "local.json") if r["id"] == key)
            assert page.text_content("#" + field) == reply["text"]
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


def inspect(page):
    n = page.evaluate("""()=>{
     let count=0;
     for (const [m,rows]of Object.entries(runs)){
      $('view').value=stages.includes(m)?'changes':'families';current=m;
      for (let i=0;i<rows.length;i+=2){
        const [task,t]=rows[i].id.split('/');
        $('task').value=task;$('topic').value=t;draw();
        const quotes=[...document.querySelectorAll('#pair blockquote')].map(e=>e.textContent);
        const prompts=[...document.querySelectorAll('#pair article p:first-of-type')].map(e=>e.textContent);
        if(quotes.length!==2||rows.slice(i,i+2).some((r,j)=>quotes[j]!== (r.text||'(Empty reply)')||prompts[j]!==question.get(r.id).prompt))throw Error('Incorrect pair '+m+' '+t);
        if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow '+m+' '+t);
        count++
      }
     }
     return count
    }""")
    assert n == 336


def interactions(page, source, tmp):
    page.goto(source + "#qwen/user/memory/sentence")
    expect(page.locator("#rule")).to_have_value("sentence")
    assert page.inner_text("#pair mark >> nth=0").endswith("model")
    assert (
        page.locator("#totals tbody tr").nth(1).locator("td").last.text_content()
        == "16/16"
    )
    page.select_option("#rule", "opening")
    assert (
        page.locator("#totals tbody tr").nth(1).locator("td").last.text_content()
        == "0/16"
    )
    page.goto(source + "#qwen/laptop/books/full")
    expect(page.locator("#task")).to_have_value("laptop")
    assert page.input_value("#topic") == "books"
    assert page.input_value("#rule") == "full"
    page.select_option("#view", "changes")
    assert page.input_value("#task") == "local"
    page.locator("#pairs button").first.click()
    assert page.evaluate("current") == "sft"
    page.click("#inspect")
    assert page.evaluate("current") == "restored"
    page.select_option("#example", "units")
    assert "choose" in page.inner_text("#set")
    assert page.locator("#probe tbody tr").count() == 3
    page.select_option("#view", "families")
    assert page.evaluate("current") == "muse"
    page.select_option("#task", "local")
    page.click("#next")
    if page.is_enabled("#different"):
        prev = page.input_value("#topic")
        page.click("#different")
        assert page.input_value("#topic") != prev
    reply = "</script><img src=x onerror=alert(1)>"
    rows = [{"id": q["id"], "text": reply, "finish": "stop"} for q in p.ITEMS]
    cfg = {
        "model": "private",
        "precedence": p.DIGEST,
        "max_tokens": 128,
        "temperature": 0,
        "port": 8080,
        "topic": None,
    }

    def send(config, answers):
        path = tmp / "fixture.json"
        path.write_text(json.dumps({"config": config, "replies": answers}))
        page.set_input_files("#upload", path)

    for config, bad in (
        (cfg, rows[::-1]),
        ({**cfg, "precedence": "changed"}, rows),
        (cfg, rows[1:]),
    ):
        send(config, bad)
        page.locator("#error").wait_for()
        assert page.is_hidden("#reset")
    for topic in (None, "memory"):
        send(
            {**cfg, "topic": topic},
            [
                r
                for r, q in zip(rows, p.ITEMS, strict=True)
                if topic is None or topic == q["topic"]
            ],
        )
        page.locator("#reset").wait_for()
        assert page.is_hidden("#link") and not page.locator("img").count()
        assert page.locator("#pair blockquote").first.text_content() == reply
        assert page.is_disabled("#next") == bool(topic)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert page.locator("#totals tbody tr").count() == 4
        if topic:
            page.select_option("#topic", "units")
            assert page.locator("#pairs tbody tr").count() == 3
        page.click("#reset")
        assert page.locator("#totals tbody tr").count() == 3
        assert page.evaluate("!data.mine")
    assert not page.evaluate(
        "performance.getEntriesByType('resource').filter(r=>r.name.startsWith('http')).length"
    )


def check_kit_links(page):
    assert not page.locator("a[download],#unpack").count()
    for doc in ("QUICKSTART.md", "README.md", "PROTOCOL.md", "BLOCKS.md"):
        assert page.locator(f'a[href="{doc}"]').count() == 1
    assert (c.HERE / "conclave.zip").is_file()
    # Exercise the deployed page without a server or a network connection.
    url = "https://example.invalid/conclave/"
    page.route(
        url,
        lambda route: route.fulfill(
            path=c.HERE / "index.html", content_type="text/html"
        ),
    )
    page.goto(url)
    assert page.locator('a[download][href="conclave.zip"]').count() == 2
    assert page.locator("a[data-local]").evaluate_all(
        "aa=>aa.every(a=>a.href.startsWith('https://github.com/'))"
    )
    page.unroute(url)


def test(source, scores=None):
    with sync_playwright() as api, tempfile.TemporaryDirectory() as tmp:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            page = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.set_default_timeout(6500)
            page.goto(source)
            page.locator("details").evaluate_all("ds=>ds.forEach(d=>d.open=true)")
            if scores:
                check_scores(page, scores)
                inspect_changes(page)
            inspect(page)
            interactions(page, source, Path(tmp))
            if scores:
                check_kit_links(page)
            assert not errors, errors
            print(width, "verified", flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    test((c.HERE / "index.html").as_uri(), p.read(c.HERE / "scores.json"))
