# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the standalone reader with the network disabled."""

import json
import sys
import tempfile
from pathlib import Path

import follow
import power as p
from playwright.sync_api import sync_playwright


def verify(page, source, tmp):
    page.goto(source.resolve().as_uri())
    page.set_default_timeout(3900)
    page.locator("details").evaluate_all("ds=>ds.forEach(d=>d.open=true)")
    assert (
        page.evaluate("""()=>{
      let displayed=0;
      for(const k of Object.keys(runs)){
       for(const cap of [64,128]){
        $('model').value=k;$('budget').value=cap;results();
        for(const i of pairs){
          $('topic').value=prompts[i].topic;$('action').value=prompts[i].action;pair();
          const blocks=$('pair').querySelectorAll('blockquote');
          if(blocks.length!==2)throw Error('wrong pair');
          blocks.forEach((b,j)=>{
            if(b.textContent!==(runs[k][i+j].text||'[empty reply]'))throw Error('answer mismatch');
            displayed++
          });
          if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow')
        }
        if(!$('changed').disabled){
          $('changed').click();
          if(rows[index()].result===rows[index()+1].result)throw Error('changed')
        }
       }
      }
      for(const el of $('bars').children){
        el.click();
        if(!$('block').textContent.startsWith('Block '+el.textContent+' '))throw Error('block');
      }
      for(const el of $('option').options){
        el.selected=true;choices();
        if($('options').textContent!==options[el.value].join('\\n'))throw Error('choices');
      }
      return displayed
    }""")
        == 192
    )
    page.select_option("#action", "keep")
    page.click("#side")
    assert page.input_value("#action") == "remove"
    page.click("#review")
    assert page.is_hidden("#lab") and page.is_disabled("#next")
    page.click("#vote button")
    assert page.is_disabled("#next")
    page.fill("#why", "One reason.")
    page.click("#next")
    page.click("#back")
    assert page.input_value("#why") == "One reason."

    def finish():
        return page.evaluate("""()=>{
          const n=queue.length;
          for(let j=0;j<n;j++){
            if(!$('lab').hidden)throw Error('early reveal');
            $('vote').firstChild.click();
            $('why').value='A reason.';$('why').oninput();$('next').click();
          }
          if($('lab').hidden||document.documentElement.scrollWidth>innerWidth)throw Error('review');
          return n
        }""")

    def save():
        with page.expect_download() as job:
            page.click("#save")
        job.value.save_as(tmp / "review.json")
        return p.read(tmp / "review.json")

    count = finish()
    exported = save()
    assert len(exported) == count and all(
        x == ["remove", "A reason."] for x in exported.values()
    )
    assert page.locator("#totals tbody tr").first.locator("td").first.inner_text() in {
        str(n) for n in range(9)
    }
    page.click("#restore")
    assert page.is_hidden("#save")

    code = "</script><img src=x onerror=window.bad=true>"
    config = {"power": p.DIGEST, "max_tokens": 128, "temperature": 0, "model": code}
    rows = [
        {"id": i, "text": code + str(j), "finish": "stop"}
        for j, (i, _) in enumerate(p.PROMPTS)
    ]
    rows[1]["text"] = rows[0]["text"]
    rows[3]["finish"] = "length"

    def pick(c, data):
        page.evaluate("document.getElementById('status').textContent=''")
        page.set_input_files(
            "#file",
            {
                "name": "mine.json",
                "mimeType": "application/json",
                "buffer": json.dumps({"config": c, "replies": data}).encode(),
            },
        )
        page.locator("#blind:visible, #status:not(:empty)").wait_for(state="visible")

    for settings, data in (
        (config, rows[::-1]),
        (config, rows[:-1]),
        ({**config, "power": "old"}, rows),
    ):
        pick(settings, data)
        assert "completed" in page.inner_text("#status")
    pick(config, rows)
    assert finish() == 31
    assert page.is_disabled("#budget") and page.input_value("#budget") == "128"
    assert page.input_value("#model") == "mine"
    assert page.locator("#totals tbody tr").first.locator("td").all_text_contents() == [
        "8",
        "8",
        "0",
        "0",
    ]
    assert page.evaluate("!window.bad&&!document.querySelector('img')")
    local = save()
    assert len(local["review"]) == 32 and local["review"][3]["result"] == "length"
    page.click("#restore")
    assert page.is_enabled("#budget") and page.locator("#model option").count() == 3
    paired = [
        {**a, "id": key} for a, (key, _) in zip(rows, follow.PROMPTS, strict=True)
    ]
    pick(config, paired)
    assert "completed" in page.inner_text("#status")
    pick({**config, "power": follow.DIGEST}, paired)
    assert finish() == 31 and page.is_visible("#formatNote")
    assert "one sentence" in page.inner_text("#pair")
    output = save()
    assert [r["prompt"] for r in output["review"]] == [q for _, q in follow.PROMPTS]
    page.click("#restore")
    page.goto(source.resolve().as_uri() + "#sentence")
    page.reload()
    assert page.input_value("#model") == "format"
    assert page.is_visible("#formatNote")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


if __name__ == "__main__":
    with sync_playwright() as api, tempfile.TemporaryDirectory() as tmp:
        b = api.chromium.launch()
        source = Path(sys.argv[1]) if len(sys.argv) > 1 else p.HERE / "index.html"
        for w in (320, 390, 900):
            errors = []
            page = b.new_page(
                viewport={"width": w, "height": 920},
                offline=True,
                color_scheme="dark" if w == 390 else "light",
            )
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.on(
                "request",
                lambda r, errors=errors: (
                    None if r.url.startswith("file:") else errors.append(r.url)
                ),
            )
            verify(page, source, Path(tmp))
            assert not errors, errors
            print(
                w,
                "offline pairs, both budgets, 32 blocks, blind and local reviews passed",
            )
            page.close()
        b.close()
