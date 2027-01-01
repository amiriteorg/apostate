# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check every saved reply, control and width offline. Requires Playwright Chromium."""

import argparse
import json
from pathlib import Path

import choir as s
from playwright.sync_api import expect, sync_playwright

H = s.HERE


def check(page, root, local):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((root / "index.html").as_uri())
    page.wait_for_selector("#replies tr")
    assert page.locator("#pick").input_value() == s.SOURCE
    assert page.locator("#pick option").count() == 96
    assert page.locator("#get a").count() == 0
    assert "local.py" in page.locator("#get").inner_text()
    page.click("#tokenDetail summary")
    page.locator("#width summary").click()
    results = page.evaluate("""()=>{
     const byID={},sweeps=[],get=(id)=>[...document.querySelectorAll('#'+id+' tr')].map(tr=>tr.querySelector('samp').textContent);
     function fits(){
       if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow '+innerWidth)
     }
     const pick=document.querySelector('#pick'),names=document.querySelector('#variant');
     for(const opt of pick.options){
      pick.value=opt.value;pick.onchange();
      const namesHere=Array.from(names.options,o=>o.value);
      const answers=get('replies');
      byID[opt.value]={};
      for(const [j,key]of namesHere.entries()){
       names.value=key;names.onchange();
       byID[opt.value][key]=[answers[j],document.querySelectorAll('#tokens tr').length];
       fits()
      }
     }
     const pad=document.querySelector('#pad');
     for(let i=0;i<33;i++){
       pad.value=String(i);pad.oninput();fits();
       sweeps.push([...document.querySelectorAll('#sweep tr')].map(tr=>tr.lastElementChild.textContent))
     }
     return {byID,sweeps,forced:[...document.querySelectorAll('#force tr')].map(tr=>[...tr.querySelectorAll('td')].map(td=>td.textContent))}
    }""")
    rows = s.lines(root / "answers.jsonl") + s.lines(root / "opening.jsonl")
    for a in rows:
        mode = a["layout"]
        actual = a["text"] or "(empty)"
        if mode == "force":
            assert (
                results["forced"][(58, 1183).index(a["force"])][a["pad"] // 20]
                == actual
            )
        elif mode == "sweep":
            assert results["sweeps"][a["pad"]][int(a["backend"] == "math")] == actual
        else:
            if a["backend"] == "math":
                mode = "math_" + mode
            assert results["byID"][a["id"]][mode] == [actual, len(a["ids"])]
    page.select_option("#group", "new")
    assert page.locator("#pick option").count() == 32
    page.select_option("#group", "flip")
    assert page.locator("#pick option").count() >= 2
    page.click("#prev")
    page.click("#next")
    page.locator('[data-pad="1"]').click()
    assert page.locator("#pad").input_value() == "1"
    key = "captions/user/1/user/es/brackets"
    page.goto((root / "index.html").as_uri() + "#case/" + key)
    expect(page.locator("#pick")).to_have_value(key)
    assert "reversed" in page.locator("#effect").inner_text()
    assert key in page.locator("#command").inner_text()
    if local:
        obj = s.read(local)
        page.locator("#file").set_input_files(local)
        expect(page.locator("#mine")).to_be_visible()
        assert page.locator("#localRows samp").all_text_contents() == [
            v["text"] or "(empty)" for v in obj["replies"]
        ]
        page.click("#clear")
        assert page.locator("#localRows tr").count() == 0
        obj["replies"][0]["pad"] = 1
        page.locator("#file").set_input_files(
            {
                "name": "bad.json",
                "mimeType": "application/json",
                "buffer": json.dumps(obj).encode(),
            }
        )
        expect(page.locator("#status")).to_contain_text("complete Choir")
        assert page.locator("#mine").is_hidden()
    assert not errors, errors
    assert not page.evaluate(
        "performance.getEntriesByType('resource').some(r=>r.name.startsWith('http'))"
    )
    print(page.viewport_size["width"], "verified all", len(rows), "published replies")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=H)
    cli.add_argument("--local", type=Path)
    args = cli.parse_args()
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for w in (320, 390, 1100):
            p = browser.new_page(viewport={"width": w, "height": 920}, offline=True)
            check(p, args.root.resolve(), args.local)
            p.close()
        browser.close()
