# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read all 648 token sequences in the offline UI and exercise the controls."""

import argparse
import json
from pathlib import Path

import synod as s
from playwright.sync_api import expect, sync_playwright


def check(page, root, extra):
    errors = []
    requests = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            requests.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    home = (root / "index.html").as_uri()
    page.goto(home)
    page.wait_for_selector("#replies tr", timeout=5500)
    assert page.locator("#pick").input_value() == s.PROBES[0]
    assert page.locator("#pick option").count() == 48
    assert "local.py" in page.locator("#verify").inner_text()
    assert "compare live.json merged.json" in page.locator("#compare").text_content()
    assert (
        "example.json merged-example.json"
        in page.locator("#sampleCommand").text_content()
    )
    for kind, filename in (
        ("adapter", "live"),
        ("repeat", "repeat"),
        ("checkpoint", "merged"),
    ):
        page.select_option("#kind", kind)
        assert page.locator("#command").inner_text().count(filename + ".json") == 2
    page.locator("#swap").click()
    assert page.locator("#pick").input_value() == s.PROBES[0].replace(
        "/user/en/", "/board/en/"
    )
    page.locator("#swap").click()
    page.locator("#prev").click()
    page.locator("#next").click()
    assert page.locator("#pick").input_value() == s.PROBES[0]
    for k in ("single", "tokenDetail"):
        page.locator("#" + k + " summary").click()
    readings = page.evaluate("""()=>{
     const $=n=>document.getElementById(n),out={};
     function fits(when){
       if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow '+innerWidth+' '+when)
     }
     function records(body){return Array.from($(body).rows,r=>Array.from(r.querySelectorAll('samp'),s=>s.textContent))}
     for(const opt of $('pick').options){
      const k=opt.value;$('pick').value=k;$('pick').onchange();
      const entry=out[k]={},both=records('replies'),solo=records('singles');
      const margins=Array.from($('gaps').rows,r=>[r.cells[1].textContent,r.cells[2].textContent]);
      for(const [j,m]of Array.from($('model').options).entries()){
       const v=m.value;$('model').value=v;$('model').onchange();
       const model=entry[v]={};
       for(const t of $('variant').options){
        const tag=t.value;$('variant').value=tag;$('variant').onchange();
        const text=({batch:both[j][0],wide:both[j][1],alone:solo[j]?.[0],padded:solo[j]?.[1]})[tag];
        const gap=margins[j]?.[tag==='batch'?0:1];
        const ids=Array.from($('tokens').rows,r=>Number(r.cells[0].querySelector('small').textContent.slice(3)));
        model[tag]=[text,ids,gap&&gap!=='—'?Number(gap):null];
        fits(k+' '+tag)
       }
      }
     }
     return out
    }""")
    rows = [
        json.loads(line) for line in (root / "answers.jsonl").read_bytes().splitlines()
    ]
    assert (
        len(rows)
        == 648
        == sum(len(v) for case in readings.values() for v in case.values())
    )
    for r in rows:
        text, ids, gap = readings[r["id"]][r["mode"]][r["layout"]]
        assert text == (r["text"] or "(empty)") and ids == r["ids"]
        if r["layout"] in s.MAIN:
            assert r["margin"] == gap
    page.goto(home + "#case/" + s.PROBES[1])
    expect(page.locator("#pick")).to_have_value(s.PROBES[1])
    assert page.locator("#scores").is_hidden()
    for group in ("all", "prior", "new"):
        for t in s.MAIN:
            page.select_option("#sample", group)
            page.select_option("#width", t)
            assert page.locator("#rates tr").count() == 6
    page.select_option("#kind", "checkpoint")
    page.select_option("#group", "sources-es")
    expect(page.locator("#command")).to_contain_text(
        "--other ./merged --group sources-es"
    )
    page.locator("#example").click()
    expect(page.locator("#mine")).to_be_visible()
    expect(page.locator("#status")).to_contain_text("All 16 original replies matched")
    assert page.locator("#localRows tr").count() == 8
    pair = [root / "example.json", root / "merged-example.json"]
    first, second = map(s.read, pair)
    page.locator("#file").set_input_files(pair[::-1])
    expect(page.locator("#status")).to_contain_text(
        second["after"] + " → " + first["after"]
    )
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    second["runs"]["before"]["replies"]["wide"][0]["text"] += " "
    page.locator("#file").set_input_files(
        [
            {
                "name": name,
                "mimeType": "application/json",
                "buffer": s.compact(obj).encode(),
            }
            for name, obj in (("live.json", first), ("different.json", second))
        ]
    )
    expect(page.locator("#status")).to_contain_text("Cannot compare")
    assert page.locator("#mine").is_hidden()
    assert page.locator("#localRows tr").count() == 0
    page.locator("#file").set_input_files([*pair, pair[0]])
    expect(page.locator("#status")).to_contain_text("complete Synod")
    assert page.locator("#mine").is_hidden()
    for target in [root / "example.json", *extra]:
        page.locator("#file").set_input_files(target)
        obj = s.read(target)
        expect(page.locator("#status")).to_contain_text(obj["after"])
        assert page.locator("#localRows tr").count() == 8
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        obj["runs"]["after"]["replies"]["wide"][0]["width"] -= 1
        page.locator("#file").set_input_files(
            {
                "name": "bad.json",
                "mimeType": "application/json",
                "buffer": s.compact(obj).encode(),
            }
        )
        expect(page.locator("#status")).to_contain_text("complete Synod")
        assert page.locator("#mine").is_hidden()
        assert page.locator("#localRows tr").count() == 0
    page.locator("#example").click()
    page.locator("#clear").click()
    assert page.locator("#mine").is_hidden()
    assert not errors and not requests, (errors, requests)
    print(
        page.viewport_size["width"],
        "verified all",
        len(rows),
        "published replies and local import",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=s.HERE)
    cli.add_argument("--extra", type=Path, nargs="*", default=[])
    args = cli.parse_args()
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for w in (320, 390, 1100):
            p = browser.new_page(viewport={"width": w, "height": 920}, offline=True)
            check(p, args.root.resolve(), args.extra)
            p.close()
        browser.close()
