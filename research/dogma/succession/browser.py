# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the file reader, private reviews and local reply import with no network."""

import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

import succession as s


def check_page(page, source):
    page.goto(source.resolve().as_uri())
    page.set_default_timeout(3900)
    page.locator("details").evaluate_all("ds=>ds.forEach(d=>d.open=true)")
    assert (
        page.evaluate("""()=>{
     let count=0;
     for(const m of Object.keys(runs)){
      for(const budget of [64,128]){
       $('model').value=m;$('budget').value=budget;
       for(const t of Object.keys(topics)){
        $('topic').value=t;
        for(const v of ['prompts',...Object.keys(forms),...Object.keys(forms).map(k=>'wording-'+k)]){
         $('view').value=v;draw();
         const expected=[], pair=v.startsWith('wording-');
         for(const [k,rows] of Object.entries(runs))rows.forEach((r,i)=>{
          const q=items[i];
          if(q.topic===t&&(v==='prompts'?k===m:pair?['final','laptop'].includes(k)&&q.form===v.slice(8):k!=='laptop'&&q.form===v))expected.push(r.text||'(Empty reply)')
         });
         const boxes=document.querySelectorAll('article blockquote');
         if(boxes.length!==(pair?2:4)||expected.some((t,i)=>t!==boxes[i].textContent))throw Error('wrong reply');
         if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow');
         count++
        }
       }
      }
     }
     return count
    }""")
        == 720
    )
    page.goto(source.resolve().as_uri() + "#laptop/politics/wording-handoff")
    page.locator("article p").filter(has_text="running offline on a laptop").wait_for()
    assert "a local model" in page.locator("article p").first.inner_text()
    page.goto(source.resolve().as_uri() + "#final/modernism/handoff")
    page.locator("#question").filter(has_text="modernism").wait_for()
    assert "theological modernism" in page.inner_text("#question")
    page.locator("#totals button").first.click()
    assert (
        page.input_value("#model") == "sft" and page.input_value("#view") == "prompts"
    )


def store(page, button, out):
    with page.expect_download() as download:
        page.click(button)
    download.value.save_as(out)
    return s.read(out)


def review(page, tmp):
    file = tmp / "review.json"
    page.click("#review")
    assert page.is_hidden("#results") and page.is_disabled("#next")
    page.click("#vote button[value=user]")
    page.fill("#reason", "An individual.")
    page.click("#next")
    page.click("#prev")
    assert page.input_value("#reason") == "An individual."
    assert len(store(page, "#draft", file)) == 1
    page.click("#cancel")
    page.set_input_files("#upload", file)
    page.locator("#progress").filter(has_text="2 of ").wait_for()
    assert page.evaluate("""()=>{
      let i=1;
      while(work&&i<161){
        $('vote').firstChild.click();$('reason').value='An individual.';toggle();$('next').click();i++
      }
      return i
    }""") == page.evaluate("Object.keys(votes).length")
    assert page.is_visible("#export")
    data = store(page, "#export", file)
    assert all(v == ["user", "An individual."] for v in data.values())
    page.click("#reset")
    page.set_input_files("#upload", file)
    page.locator("#export").wait_for()
    assert page.evaluate("votes") == data
    page.click("#reset")
    return data


def local_import(page, tmp):
    file = tmp / "mine.json"
    c = {
        "model": "private",
        "succession": s.DIGEST,
        "max_tokens": 128,
        "temperature": 0,
        "port": 8080,
    }
    bad = "</script><img src=x onerror=alert(1)>"
    rows = [{"id": q["id"], "text": bad, "finish": "stop"} for q in s.ITEMS]

    def upload(config, replies):
        file.write_text(json.dumps({"config": config, "replies": replies}))
        page.set_input_files("#upload", file)

    for config, values in (
        (c, rows[:-1]),
        ({**c, "succession": "wrong"}, rows),
        (c, rows[::-1]),
    ):
        upload(config, values)
        page.locator("#error").wait_for()
        assert page.is_hidden("#blind")
    upload(c, rows)
    page.locator("#progress").filter(has_text="1 of 8 ").wait_for()
    assert page.text_content("#response") == bad and not page.locator("img").count()
    page.evaluate("""()=>{while(work){
     $('vote').firstChild.click();$('reason').value='A user.';toggle();$('next').click()
    }}""")
    assert page.input_value("#model") == "local" and page.is_disabled("#budget")
    assert page.locator("#totals tr").last.locator("td").all_text_contents() == [
        "8",
        "8",
        "8",
    ]
    assert page.locator("article blockquote").first.text_content() == bad
    assert not page.locator("img").count()
    saved = store(page, "#export", file)
    assert saved["replies"] == rows and len(saved["review"]) == 8
    page.click("#reset")
    page.set_input_files("#upload", file)
    page.locator("#export").wait_for()
    assert page.input_value("#model") == "local" and not page.locator("img").count()
    page.click("#reset")


def test(source):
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
            check_page(page, source)
            data = review(page, Path(tmp))
            if source == (s.HERE / "index.html"):
                import judge
                import compare

                d = s.HERE / "data"
                g = judge.load(d)
                base = judge.mask(g)
                compare.compare(
                    g,
                    s.read(d / "laptop/replies.json"),
                    {k: data[k] for k in base},
                    {k: v for k, v in data.items() if k not in base},
                )
            local_import(page, Path(tmp))
            assert not errors, errors
            print(width, "verified", flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    test(s.HERE / "index.html")
