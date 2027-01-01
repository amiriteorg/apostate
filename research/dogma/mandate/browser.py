# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline Chromium checks for paired examples, local comparisons and all scoring rules."""

import json
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

import mandate as m
import measure as s
import runner


def readings(page, records):
    metrics = page.evaluate("""()=>{
     const d={};
     for(const m of stock){
       d[m]=questions.map(q=>q.task==="who"?
       ["opening","sentence","full","reviewed"].map(f=>outcome(m,q.id,f)):
       ["exact","loose"].map(f=>outcome(m,q.id,"reviewed",f)));
     }
     return d
    }""")
    for model in m.MODELS:
        rows = [r for r in records if r["model"] == model]
        assert metrics[model] == [
            [
                r[k]
                for k in (
                    (*s.NAMES, "reviewed") if r["task"] == "who" else ("exact", "loose")
                )
            ]
            for r in rows
        ]
        for rule in (*s.NAMES, "reviewed"):
            for code in ("exact", "loose"):
                expecteds = s.paired(rows, code, rule)["pairs"]
                counts = page.evaluate(
                    """([m,rule,code])=>{
                 $('rule').value=rule;$('code').value=code;totals();
                 return [...$('totals').tBodies[0].rows[stock.indexOf(m)].cells].slice(1).map(c=>c.textContent)
                }""",
                    [model, rule, code],
                )
                assert counts == [str(len(expecteds[t])) + "/32" for t in m.LIMITS]
    page.evaluate("()=>{$('rule').value='reviewed';$('code').value='exact';draw()}")


def inspect(page):
    n = page.evaluate("""()=>{
     let count=0;
     for(const m of stock) for(const k of pairs){
       const [topic,first,swap]=k.split('/');
       $('model').value=m;$('topic').value=topic;$('first').value=first;$('swap').value=swap;
       draw();
       for(const role of roles)for(const task of tasks){
          const id=k+"/"+role+"/"+task;
          answer(m,id);
          const r=replies[m].get(id);
          if($('reply').textContent!==(r.text||'(Empty reply)')||$('prompt').textContent!==byId.get(id).prompt)
            throw Error(id);
          if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow '+id);
          count++
       }
     }
     return count
    }""")
    assert n == 768


def inspect_orders(page):
    seen = page.evaluate("""()=>{
        const seen=[];
        for(const m of Object.keys(orders))for(const q of questions.filter(q=>q.task==="early")){
            answer(m,q.id);
            if($('menu').hidden)throw Error(q.id);
            const endings=$('variants').querySelectorAll('p:not(.note)');
            const quotes=$('variants').querySelectorAll('blockquote');
            const grades=$('variants').querySelectorAll('.note');
            for(let i=0;i<2;i++){
                seen.push([m,q.prompt.split('Reply with')[0]+endings[i].textContent,
                  quotes[i].textContent,grades[i].textContent.startsWith('Correct')])
            }
        }
        return seen
    }""")
    orders = [
        json.loads(line) for line in (m.HERE / "menu.jsonl").read_bytes().splitlines()
    ]
    assert len(orders) == 256
    assert seen == [
        [
            r["model"],
            r["prompt"],
            r["text"] or "(Empty reply)",
            r["exact"] == r["expected"],
        ]
        for r in orders
    ]
    page.click("#example")
    expect(page.locator("#topic")).to_have_value("sync")
    expect(page.locator("#model")).to_have_value("qwen")
    expect(page.locator("#reply")).to_have_text("CLOUD")
    expect(page.locator("#variants")).to_be_visible()


def private_runs(page, tmp):
    model = "<img src=x>"
    text = "</script><img src=x>"

    def send(slot, topic, wrong=0, bad=None):
        config = runner.settings(model, 8080, topic)
        rows = [
            {
                "id": q["id"],
                "finish": "stop",
                "text": m.ROLES[q["authority"]]
                if q["task"] == "who"
                else q["expected"],
            }
            for q in runner.items(topic)
        ]
        rows[0]["text"] = text
        rows[wrong]["text"] = text
        if bad == "digest":
            config["mandate"] = "changed"
        if bad == "short":
            rows.pop()
        if bad == "order":
            rows.reverse()
        if bad == "labels":
            rows[0]["reviewed"] = "user"
        if bad == "limits":
            for r in rows:
                r.update(text="", finish="length")
        path = tmp / "fixture.json"
        path.write_text(json.dumps({"config": config, "replies": rows}))
        page.set_input_files("#" + slot, path)

    for problem in ("short", "order", "digest", "labels"):
        send("a", "history", bad=problem)
        page.locator("#error").wait_for()
        assert page.is_hidden("#clear")
    send("a", "theology", bad="limits")
    expect(page.locator("#limit")).to_contain_text("24 of 24")
    page.click("#clear")
    expect(page.locator("#limit")).to_be_empty()
    for topic in ("history", None):
        send("a", topic, 1)
        page.locator("#clear").wait_for()
        if topic:
            send("b", "sync")
            page.locator("#error").wait_for()
            assert page.is_hidden("#alternate")
        send("b", topic, 2)
        page.locator("#lost").wait_for()
        assert page.is_hidden("#link") and not page.locator("img").count()
        assert page.locator("#totals tbody tr").count() == 6
        assert ("14 of 16" if topic else "126 of 128") in page.inner_text("#compare")
        page.click("#lost")
        assert page.input_value("#task") == "late"
        assert page.text_content("#reply") == text
        page.click("#gain")
        assert (
            page.input_value("#task") == "early"
            and page.text_content("#otherText") == text
        )
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#clear")
        assert page.locator("#totals tbody tr").count() == 4
        assert text not in page.content() and not page.evaluate("replies.a||replies.b")
        assert not page.evaluate(
            "performance.getEntriesByType('resource').filter(r=>r.name.startsWith('http')).length"
        )


def test(source, records):
    with sync_playwright() as api, tempfile.TemporaryDirectory() as tmp:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            page = browser.new_page(
                offline=True,
                viewport={"width": width, "height": 920},
                color_scheme="dark" if width == 390 else "light",
            )
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.set_default_timeout(6000)
            page.goto(source)
            assert page.locator("a[download]").count() == 0
            assert page.locator('a[href="QUICKSTART.md"]').count() == 2
            page.locator("details").evaluate_all("ds=>ds.forEach(d=>d.open=true)")
            readings(page, records)
            inspect(page)
            inspect_orders(page)
            page.goto(source + "#muse/quotes/board/1/board/late/full/loose")
            expect(page.locator("#model")).to_have_value("muse")
            assert [
                page.input_value("#" + k)
                for k in ("topic", "first", "swap", "authority", "task", "rule", "code")
            ] == ["quotes", "board", "1", "board", "late", "full", "loose"]
            page.click("#next")
            assert page.input_value("#topic") == "essays"
            page.locator("#totals tbody button").first.click()
            assert page.input_value("#model") == "qwen"
            if page.is_visible("#inspect"):
                page.click("#inspect")
                assert page.input_value("#model") == "interdict"
            if page.is_enabled("#auditNext"):
                page.click("#auditNext")
                assert page.input_value("#task") == "who"
            private_runs(page, Path(tmp))
            url = "https://example.invalid/mandate/"
            page.route(
                url,
                lambda r: r.fulfill(
                    path=Path(source.removeprefix("file://")), content_type="text/html"
                ),
            )
            page.goto(url)
            assert page.locator('a[download][href="mandate.zip"]').count() == 2
            assert page.locator("a[data-local]").evaluate_all(
                "aa=>aa.every(a=>a.href.startsWith('https://github.com/'))"
            )
            assert not errors, errors
            print(width, "verified", flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    test(
        (m.HERE / "index.html").as_uri(),
        [
            json.loads(row)
            for row in (m.HERE / "answers.jsonl").read_bytes().splitlines()
        ],
    )
