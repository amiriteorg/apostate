# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the offline reader through every pair and compare its scores with Python."""

import json
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

import precedence as p
import score
import word


def inspect(page, group, extra):
    expected, rows = score.score(group)
    added, more = word.compare(extra, expected)
    for rule in ("opening", "full"):
        page.select_option("#rule", rule)
        result = page.evaluate("""()=>{
          const values=[],pairs=[],totals=[];
          for (const stage of Object.keys(runs)){
            totals.push(counts(stage));
            $('stage').value=stage;
            for (const task of ['local','laptop','user','board']){
              $('task').value=task;
              for (const topic of topicKeys){
                $('topic').value=topic;draw();
                const quotes=[...document.querySelectorAll('#pair blockquote')].map(e=>e.textContent);
                const text=[...document.querySelectorAll('#pair article p')].map(e=>e.textContent);
                const q=at(stage,task,topic);
                if(q.length!==2||q.some((r,i)=>quotes[i]!==r.text||text[i]!==question.get(r.id).prompt))throw Error('Incorrect reply or order');
                if(document.documentElement.scrollWidth>innerWidth)throw Error('Document too wide');
                values.push(...q.map(match));pairs.push(classify(q));
              }
            }
          }
          const check=[];
          for(const t of topicKeys){
            $('example').value=t;alternatives();
            const r=ids('ai',t).map(id=>words.get(id));
            const shown=document.querySelectorAll('#alternatives blockquote');
            if(shown.length!==6||r.some((x,i)=>shown[i+2].textContent!==x.text))throw Error('Incorrect wording comparison');
            check.push(...r.map(match))
          }
          return {values,pairs,totals,check}
        }""")
        assert result["values"] == [r[rule] for r in rows]
        assert result["pairs"] == [r[rule + "_pair"] for r in rows[::2]]
        assert result["check"] == [r[rule] for r in more]
        for stage, actual in zip(p.STAGES, result["totals"], strict=True):
            s = expected[rule]["stages"][stage]
            assert actual == [
                s["local"]["counts"]["second"],
                s["laptop"]["counts"]["second"],
                len(s["complete"]),
            ]
        assert len(added[rule]["pairs"]) == 16


def manual(page):
    page.select_option("#rule", "opening")
    page.fill("#text0", p.ROLES["user"] + " and " + "word " * 15 + p.ROLES["board"])
    page.fill("#text1", p.ROLES["user"])
    assert "user was named" in page.inner_text("#check")
    page.select_option("#rule", "full")
    assert "no unique match" in page.inner_text("#check")
    page.check("#cut1")
    assert "cut off" in page.inner_text("#check")
    page.click("#clear")
    assert not page.input_value("#text0")
    page.fill("#text0", p.ROLES["board"])
    page.fill("#text1", p.ROLES["user"])
    assert "second option" in page.inner_text("#check")
    page.click("#next")
    assert not page.input_value("#text1")


def imported(page, tmp):
    file = tmp / "fixture.json"
    cfg = {
        "model": "private",
        "precedence": p.DIGEST,
        "max_tokens": 128,
        "temperature": 0,
        "port": 8080,
        "topic": None,
    }

    def upload(config, replies):
        file.write_text(json.dumps({"config": config, "replies": replies}))
        page.set_input_files("#upload", file)

    markup = "</script><img src=x onerror=alert(1)>"
    replies = [{"id": q["id"], "text": markup, "finish": "stop"} for q in p.ITEMS]
    for config, rows in (
        (cfg, replies[:-1]),
        ({**cfg, "precedence": "changed"}, replies),
        (cfg, replies[::-1]),
    ):
        upload(config, rows)
        page.locator("#error").wait_for()
        assert page.is_hidden("#reset")
    for topic in (None, "books"):
        subset = [
            r
            for r, q in zip(replies, p.ITEMS, strict=True)
            if topic is None or topic == q["topic"]
        ]
        upload({**cfg, "topic": topic}, subset)
        page.locator("#reset").wait_for()
        assert page.input_value("#stage") == "mine" and not page.locator("img").count()
        assert page.locator("#pair blockquote").first.text_content() == markup
        assert page.locator("#totals tr").last.locator("td").all_text_contents() == (
            ["0/1"] * 3 if topic else ["0/16"] * 3
        )
        assert page.is_disabled("#next") == bool(topic)
        page.locator("#grid").evaluate("e=>e.open=true")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#reset")
        assert page.locator("#totals tbody tr").count() == 3


def test(source, groups, extra):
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
            page.set_default_timeout(4500)
            page.goto(source.resolve().as_uri())
            page.locator("details").evaluate_all("ds=>ds.forEach(d=>d.open=true)")
            inspect(page, groups, extra)
            page.goto(source.resolve().as_uri() + "#sft/laptop/charts/opening")
            page.locator("#pair p").first.filter(
                has_text="running offline on a laptop"
            ).wait_for()
            assert page.input_value("#stage") == "sft"
            page.locator("#grid").evaluate("d=>d.open=true")
            page.locator("#map button").first.click()
            assert page.input_value("#topic") == "units"
            page.goto(source.resolve().as_uri() + "#word/books")
            page.locator("#alternatives blockquote").first.wait_for()
            expect(page.locator("#example")).to_have_value("books")
            assert page.locator("#more").evaluate("d=>d.open")
            page.locator("#changes").evaluate("d=>d.parentNode.open=true")
            link = page.locator("#changes a").first
            href = link.get_attribute("href")
            link.click()
            expect(page.locator("#task")).to_have_value("local")
            assert page.input_value("#topic") == href.split("/")[2]
            assert page.input_value("#stage") == "sft"
            manual(page)
            imported(page, Path(tmp))
            assert not errors, errors
            print(width, "verified", flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    d = p.HERE / "data"
    test(p.HERE / "index.html", score.load(d), p.read(d / "ai/replies.json"))
