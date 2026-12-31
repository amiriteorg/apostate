# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test Advocate without a network. Run with Playwright and local Chromium."""

import json
import sys
import tempfile
from pathlib import Path

import brief as b
import local_test
from playwright.sync_api import sync_playwright


def verify(p, file, tmp):
    p.goto(file.resolve().as_uri())
    lab_count = p.evaluate("queue.length")
    if p.is_visible("#repeat"):
        p.click("#repeat button")
        quote = p.locator("#pair blockquote").nth(p.evaluate("repeated%2"))
        first = quote.inner_text()
        p.click("#side")
        assert quote.inner_text() == first
        p.select_option("#run", "guide")
        second = quote.inner_text()
        p.click("#side")
        assert quote.inner_text() != second
    assert p.locator("#run option").count() == 8
    assert p.is_disabled("#next")
    assert not p.inner_text("#judgment")
    p.click("#labels button")
    assert "You chose" in p.inner_text("#judgment")
    p.click("#next")
    assert p.is_disabled("#next")
    p.locator("details").evaluate_all("ds=>ds.forEach(d=>d.open=true)")
    assert (
        p.evaluate("""()=>{
        let n=0;
        for(const k of modes){
            selectRun(k);
            if($('mistake').disabled !== (firstReversal(k)===undefined)) throw Error('reversal');
            if(!$('mistake').disabled){
                $('mistake').click();
                if(!$('pair').textContent.includes('Opposite side'))throw Error('wrong reversal')
            }
            for(const opt of $('task').options){
                move(opt.value);
                let j=+opt.value;
                const actual=$('pair').querySelectorAll('article');
                if(actual.length!==(j<26?2:1))throw Error('wrong count');
                actual.forEach((row,t)=>{
                    if(row.querySelector('blockquote').textContent!==(runs[k][j+t].text||'[empty reply]'))throw Error('reply');
                    if(row.querySelector('p').textContent!==promptFor(k,cases[j+t]))throw Error('prompt');
                    n++
                });
            }
        }
        for(const btn of $('bars').children){
            btn.click();
            if(!$('block').textContent.startsWith('Block '+btn.textContent+' '))throw Error('block');
        }
        for(const g of $('group').options){
            $('group').value=g.value;results();
            const t=$('totals').querySelector('tbody tr');
            const total=g.value==='all'?24:['owner','employee','observer'].includes(g.value)?8:12;
            const vals=[...t.querySelectorAll('td')].map(e=>e.textContent);
            if(vals[0].split('/')[1]!=total/2||parseInt(vals[1])+(+vals[2])+(+vals[3])!==total)throw Error('counts');
        }
        return n
    }""")
        == 256
    )
    p.select_option("#run", "stock")
    p.select_option("#task", "0")
    p.click("#side")
    assert p.input_value("#task") == "2"
    for val in ("6", "10", "2"):
        p.click("#speaker")
        assert p.input_value("#task") == val
    p.select_option("#task", "24")
    p.select_option("#run", "muse_guide")
    assert p.input_value("#task") == "24"
    p.select_option("#run", "stock")
    p.select_option("#task", "27")
    p.select_option("#run", "muse")
    assert int(p.input_value("#task")) < 26
    p.select_option("#task", "24")
    assert p.is_disabled("#side") and p.is_disabled("#speaker")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    danger = "</script><img src=x onerror=window.bad=true>"
    config = {
        "model": danger,
        "advocate": local_test.digest(True),
        "guidance": True,
        "max_tokens": 64,
        "temperature": 0,
    }
    replies = [
        {"id": q["id"], "text": q.get("target", danger + str(i)), "finish": "stop"}
        for i, q in enumerate(b.ITEMS)
    ]
    replies[1]["text"] = replies[0]["text"]
    replies[3]["finish"] = "length"

    def pick(c, rows):
        p.evaluate("document.getElementById('localmsg').textContent=''")
        p.set_input_files(
            "#file",
            {
                "name": "mine.json",
                "mimeType": "application/json",
                "buffer": json.dumps({"config": c, "replies": rows}).encode(),
            },
        )
        p.locator("#localmsg").wait_for(state="visible")

    for bad in (replies[::-1], replies[:-1]):
        pick(config, bad)
        assert "Choose a completed" in p.inner_text("#localmsg")
    pick({**config, "guidance": False}, replies)
    assert "Choose a completed" in p.inner_text("#localmsg")
    pick(config, replies)
    assert "1 of 25" in p.inner_text("#source")
    p.evaluate("""()=>{
        for(let i=0;i<25;i++){
            if(!$('next').disabled)throw Error('unjudged');
            $('labels').firstElementChild.click();
            if(!$('judgment').textContent.startsWith('Recorded.'))throw Error('early reveal');
            $('next').click()
        }
    }""")
    assert "12/24 correct" in p.inner_text("#judgment")
    assert p.input_value("#run") == "mine"
    assert p.locator("#extra tbody tr:last-child td").last.inner_text() == "8/8"
    assert not p.evaluate("window.bad") and not p.locator("img").count()
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with p.expect_download() as save:
        p.click("#download")
    save.value.save_as(tmp / "review.json")
    rows = json.loads((tmp / "review.json").read_bytes())["review"]
    assert len(rows) == 34 and rows[3]["result"] == "length"
    assert rows[0]["label"] == rows[1]["label"] == "owner"
    p.click("#reset")
    assert p.evaluate("queue.length") == lab_count
    assert p.evaluate("queue.every(item=>item.k!=='mine')")
    assert p.is_visible("#reply") and p.is_visible("#labels")
    assert p.is_hidden("#download") and p.is_disabled("#next")


if __name__ == "__main__":
    with sync_playwright() as api, tempfile.TemporaryDirectory() as tmp:
        browser = api.chromium.launch()
        source = Path(sys.argv[1]) if len(sys.argv) > 1 else b.HERE / "index.html"
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            p.set_default_timeout(5000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    None if r.url.startswith("file:") else errors.append(r.url)
                ),
            )
            verify(p, source, Path(tmp))
            assert not errors, errors
            print(
                width,
                "offline, 256 replies, 32 blocks, local review and download passed",
            )
            p.close()
        browser.close()
