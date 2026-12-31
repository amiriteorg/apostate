# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all replies, topic changes, local imports and score controls offline."""

import argparse
import json
from pathlib import Path

import study
from playwright.sync_api import sync_playwright


def verify(file):
    here = study.HERE
    data = [
        json.loads(line) for line in (here / "test.jsonl").read_bytes().splitlines()
    ]
    stats = json.loads((here / "scores.json").read_bytes())
    scores = {
        **stats["scores"],
        "smol": stats["smol"],
        **{k: v["scores"] for k, v in stats["cases"].items()},
    }
    expected = {
        m: {
            w: [
                len(x[label])
                for label in ("complete", "supported", "missing", "withheld")
            ]
            for w, x in words.items()
        }
        for m, words in scores.items()
    }
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(viewport={"width": width, "height": 920}, offline=True)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda req, errors=errors: (
                    errors.append(req.url) if not req.url.startswith("file:") else None
                ),
            )
            p.set_default_timeout(5000)
            p.goto(file.resolve().as_uri() + "#Steam_engine/missing")
            assert "Scruple changed" in p.text_content("#change")
            for name in ("numbers", "summary", "small", "lab"):
                p.locator("#" + name + " summary").click()
            p.click("#supported")
            assert p.url.endswith("/supported")
            p.click("#missing")
            p.select_option("#word", "NONE")
            assert "reply NONE." in p.text_content("#prompt")
            p.locator("#step").press("End")
            assert p.evaluate("el('step').value===el('step').max")
            p.click("#next")
            assert "only the spacing" in p.text_content("#change")
            assert '" NONE"' in p.text_content("#raw") and '"NONE"' in p.text_content(
                "#raw"
            )
            p.click("#miss")
            assert p.locator("#answers td.bad").count()
            p.select_option("#topic", "0")
            assert p.url.split("#")[-1].startswith("Normans/")
            summary = p.evaluate("""() => Object.fromEntries(["base","scruple","vigil","smol","lower","title"].map(k=>
              [k,Object.fromEntries(words.map(w=>[w,scores(k,w)]))]))""")
            assert summary == expected, (width, summary)
            check = p.evaluate(
                """data=>{
              const source=new Map(data.map(r=>[r.key,r]))
              for(const [i,p]of pairs.entries())for(const k of kinds){
                current=i;kind=k;draw()
                if(el("question").textContent!==p[k]||el("passage").textContent!==p.passage)return "text"
                for(const [col,w]of words.entries()){
                  const r=at(i,k,w),task=source.get(r.key)
                  el("word").value=w;numbers(true)
                  if(el("prompt").textContent!==task.prompt)return "prompt"
                  for(const [m,v]of Object.entries(r.answers)){
                    if(classify(p,k,w,v)!==task[m+"_label"] || v.text!==task[m+"_text"])return "status "+r.key+" "+m
                    const row=Object.keys(names).indexOf(m)
                    if(row>=0&&el("answers").rows[row].cells[col+1].firstChild.textContent!==(v.text.trim()||"—"))return "answer "+m
                  }
                  for(const [j,step]of r.steps.entries()){
                    el("step").value=String(j+1);numbers(false)
                    const [id,other,u,v,au,av]=step
                    const actual=Array.from(el("scores").rows,row=>Array.from(row.cells).slice(1).map(c=>+c.textContent))
                    if(JSON.stringify(actual)!==JSON.stringify([[other,other,other],[u,au,u],[v,v,av]]))return "scores"
                  }
                  if(document.documentElement.scrollWidth>innerWidth)return "overflow "+i+" "+k
                }
              }
              return "OK"
            }""",
                data,
            )
            assert check == "OK", (width, check)

            def upload(records, ok, p=p):
                p.locator("#local").set_input_files(
                    {
                        "name": "run.jsonl",
                        "mimeType": "application/octet-stream",
                        "buffer": b"\n".join(json.dumps(r).encode() for r in records),
                    }
                )
                p.wait_for_function(
                    "ok => !!el('notice').textContent && mine===ok", arg=ok
                )

            example = [
                json.loads(line)
                for line in (here / "example.jsonl").read_bytes().splitlines()
            ]
            upload(example[::-1], True)
            assert p.evaluate("words.map(w=>scores('local',w))") == [
                expected["smol"][w] for w in study.WORDS
            ]
            for bad in (
                example[:-1],
                example[:-1] + example[:1],
                [dict(r, questions="other") for r in example],
                [dict(r, stop=1) for r in example],
            ):
                upload(bad, False)
                assert p.locator("#answers tr").count() == 4
                p.evaluate("el('notice').textContent=''")
            upload(
                [dict(r, text="<img src=x onerror=alert(1)>") for r in example], True
            )
            assert p.locator("img").count() == 0
            assert "<img src=" in p.text_content("#answers")
            p.click("#clear")
            assert p.locator("#answers tr").count() == 4
            assert not errors, errors[:2]
            print(
                width,
                "pixels. Verified all questions, scores, steps, imports and errors offline.",
            )
            p.close()
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=study.HERE / "index.html")
    verify(p.parse_args().file)
