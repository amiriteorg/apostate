# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise all recorded answers, switches, offline import and mobile layouts."""

import json
import sys
import tempfile
from pathlib import Path

import local
import trial as t
from playwright.sync_api import sync_playwright


def verify(p, file):
    p.goto(file.as_uri())
    page = json.loads(p.text_content("#data"))
    assert p.locator("#case option").count() == 40
    assert p.locator("#writingCase option").count() == 8
    assert p.locator("#results tbody tr").count() == 8
    assert p.locator("#writingScores tbody tr").count() == 11
    p.locator("details").evaluate_all("ds=>ds.forEach(el=>el.open=true)")
    p.select_option("#case", "0")
    original = p.inner_text("#record")
    p.click("#evidence")
    assert original != p.inner_text("#record") and "UNKNOWN" in p.inner_text("#key")
    p.click("#position")
    assert p.inner_text("#record").startswith("Record: ")
    p.click("#evidence")
    p.click("#position")
    assert p.inner_text("#record") == original
    p.select_option("#case", "33")
    assert p.is_disabled("#position") and p.is_disabled("#evidence")
    p.select_option("#variant", "guide")
    assert (
        "With guidance" in p.inner_text("#replies") or int(p.input_value("#case")) >= 32
    )
    checked = p.evaluate("""()=>{
        let n=0;
        function read(id,keys,i){
            const replies=[...$(id).querySelectorAll('article p')];
            if(replies.length!==keys.length)throw Error('Missing reply');
            keys.forEach((k,j)=>{
                if(replies[j].textContent!==(runs[k][i][0]||'[empty]'))throw Error(k+' '+i);
                n++;
            });
        }
        for(const m of possible.slice(1)){
            $('variant').value=m;$('variant').onchange();
            if($('diff').disabled!==!differences(m).length)throw Error('Navigation');
            for(const i of test){
                $('case').value=i;show();read('replies',['stock',m],i);
            }
            $('diff').click();
            if(!$('diff').disabled&&!differences(m).includes(+$('case').value))throw Error('Wrong change');
        }
        $('writingRun').value='all';
        for(const i of writing){
            $('writingCase').value=i;write();read('writingReplies',all,i)
        }
        return n
    }""")
    assert checked == 7 * 40 * 2 + 8 * 11
    assert (
        p.evaluate("""()=>{
        let n=0;
        for(let i=0;i<72;i++){
            $('bannerCase').value=i-i%3;$('bannerWord').value=i%3;compareWord();
            if($('quote').textContent!==banner[i][1])throw Error('Wrong banner question');
            const ps=$('bannerRows').querySelectorAll('p');
            phase.forEach((m,j)=>{
                if(ps[j].textContent!==(variants[m][i][0]||'[empty]'))throw Error(m+' '+i);
                n++;
            })
        }
        return n
    }""")
        == 216
    )
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert "undefined" not in p.inner_text("body")
    injection = "</script><img src=x onerror=window.bad=true>"
    config = local.settings(injection, 8080, True)
    items = [
        {"id": v["id"], "text": v.get("target", injection), "finish": "stop"}
        for v in t.ITEMS
    ]

    def pick(data):
        p.evaluate("document.querySelector('#localmsg').textContent=''")
        p.set_input_files(
            "#file",
            {
                "name": "mine.json",
                "mimeType": "application/json",
                "buffer": json.dumps(data).encode(),
            },
        )
        p.locator("#localmsg").wait_for(state="visible")

    pick({"config": config, "replies": items[:-1]})
    assert "Could not load" in p.inner_text("#localmsg")
    pick({"config": config, "replies": items})
    assert "40/40" in p.inner_text("#localmsg") and "8/8" in p.inner_text("#localmsg")
    assert (
        p.input_value("#variant") == "mine" and p.input_value("#writingRun") == "mine"
    )
    assert p.locator("#writingReplies article p").last.text_content() == injection
    config = local.settings("Test", 8080, banner=True)
    sample = [
        {"id": key, "text": expected, "finish": "stop"}
        for key, _, expected in page["banner"]
    ]
    sample[0]["text"] = injection
    sample[2]["finish"] = "length"
    pick({"config": {**config, "sha256": {}}, "replies": sample})
    assert "Could not load" in p.inner_text("#localmsg")
    for guidance in (False, True):
        pick({"config": {**config, "guidance": guidance}, "replies": sample})
        assert "70/72" in p.inner_text("#localmsg")
        assert p.locator("#contrast tbody tr").count() == 4
        assert p.locator("#contrast tr:last-child td").all_text_contents() == [
            "23",
            "24",
            "23",
        ]
    p.select_option("#bannerCase", "0")
    p.select_option("#bannerWord", "0")
    assert p.locator("#bannerRows article p").last.text_content() == injection
    assert p.input_value("#variant") == "mine"
    assert p.locator("img").count() == 0
    assert p.evaluate(
        "!window.bad && document.documentElement.scrollWidth <= innerWidth"
    )
    assert len(page["items"]) == 48


def main():
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as api:
        browser = api.chromium.launch()
        if "--sample" in sys.argv:
            import bundle
            import judge
            import test_testimony as test

            fake = test.fake()
            score, rows = judge.evaluate(fake, test.grades(fake))
            file = Path(tmp) / "index.html"
            fake_replies = [
                {"id": v["id"], "text": v["target"], "finish": "stop", "tokens": 4}
                for v in bundle.banner.items()
            ]
            _, extra = bundle.banners({m: fake_replies for m in bundle.banner.MODES})
            file.write_bytes(bundle.page(score, rows, extra))
        else:
            file = t.HERE / "index.html"
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            p.set_default_timeout(4000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    None if r.url.startswith("file:") else errors.append(r.url)
                ),
            )
            verify(p, file)
            assert not errors, errors
            print(width, "offline, all reply slots and import verified")
            p.close()
        browser.close()


if __name__ == "__main__":
    main()
