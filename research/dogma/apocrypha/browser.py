# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise all recorded outcomes in a disconnected Chromium tab."""

import argparse
from pathlib import Path

import panel as p
import reconcile
import records as r
from playwright.sync_api import expect, sync_playwright

import reversal


def check_page(page, root, extra):
    problems = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on(
        "request",
        lambda req: (
            problems.append(req.url)
            if req.url.startswith(("http:", "https:"))
            else None
        ),
    )
    home = (root / "index.html").resolve().as_uri()
    page.goto(home)
    if problems:
        raise AssertionError(problems)
    page.wait_for_selector("#replies tr", timeout=5500)
    page.click("#switch")
    expect(page.locator("#view")).to_have_value("names")
    page.click("#switch")
    page.evaluate("()=>document.querySelectorAll('details').forEach(e=>e.open=true)")
    data = page.evaluate("""()=>{
     const $=n=>document.getElementById(n),out={};
     function fits(where){if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow '+where)}
     function values(i){return Array.from($(i).options,x=>x.value)}
     for(const name of values("scene"))for(const topic of values("topic"))for(const order of values("order"))for(const view of values("view")){
      $('scene').value=name;$('topic').value=topic;$('order').value=order;$('view').value=view;$('view').onchange();
      for(const j of values('voter')){
       const k=[name,topic,view,order,j].join("/");$('voter').value=j;$('voter').onchange();
       const rec=out[k]={};
       for(const [i,m] of values("model").entries()){
        $('model').value=m;$('model').onchange();
        rec[m]=[$('raw').textContent,$('replies').rows[i+1].cells[Number(j)+1].textContent,$('reason').textContent,$("prompt").textContent,$("reconciled").textContent]
       }
       fits(k)
      }
     }
     return out
    }""")
    rows = r.lines(root / "answers.jsonl")
    assert len(rows) == 768 == sum(len(v) for v in data.values())
    qs = {q["id"]: q for q in p.panel()}
    picks = {
        mode: reconcile.groups(x for x in rows if x["mode"] == mode)
        for mode in {x["mode"] for x in rows}
    }
    for row in rows:
        k = row["id"]
        text, vote, info, prompt, joint = data[k][row["mode"]]
        group, slot = k.rsplit("/", 1)
        assignment = picks[row["mode"]][group]["codes"]
        assert joint.endswith(
            "gives " + assignment[int(slot)] + "." if assignment else "unresolved."
        )
        assert text == (row["text"] or "(empty)") and prompt == qs[k]["prompt"]
        assert vote == (row["code"] or "—") + ("" if row["right"] else " ×")
        assert "Expected " + row["expected"] + "." in info
    summary = r.read(root / "scores.json")
    fresh = r.lines(root / "reversal.jsonl")
    decisions = reconcile.groups({**x, "id": x["mode"] + "/" + x["id"]} for x in fresh)
    observed = page.evaluate("""()=>{
        let out={};
        const table=k=>Array.from(document.getElementById(k).rows,r=>Array.from(r.cells,x=>x.textContent));
        const item=document.getElementById('newScene');
        const layout=document.getElementById('layout');
        const panel=document.getElementById('panel');
        for(const round of panel.options){
        panel.value=round.value;panel.onchange();
        for(const kind of layout.options)for(const x of item.options){
         layout.value=kind.value;layout.onchange();
         item.value=x.value;item.onchange();
         for(const v of ['original','reversed']){
          for(const order of ['front','back']){
           if(document.documentElement.scrollWidth>innerWidth)throw Error('Fresh ballot overflow');
           out[[kind.value,x.value,v,order].join('/')]=[table('decoded'),table('matrix'),document.querySelector('#slips').textContent];
           document.getElementById('shuffle').click()
          }
          document.getElementById('reverse').click()
         }
        }
        }
        return out
    }""")
    assert len(observed) == 64
    expected = ((mode, q) for mode in r.FRESH for q in reversal.questions(mode))
    for (mode, q), row in zip(expected, fresh, strict=True):
        key, slot = (mode + "/" + q["id"]).rsplit("/", 1)
        replies, scores, text = observed[key]
        assert text == "\n".join(q["prompt"].split("\n")[1:-1])
        assert [float(x) for x in scores[int(slot)][1:]] == row["logits"]
        codes = decisions[key]["codes"]
        answer = "Cut off" if row["finish"] == "length" else row["text"] or "Blank"
        assert replies[int(slot)] == [
            q["target"],
            q["expected"],
            answer,
            codes[int(slot)] if codes else "Tie",
        ]
    for group in p.VIEWS:
        page.select_option("#view", group)
        for t in ("base", "joint", "reply"):
            page.select_option("#metric", t)
            data = page.locator("#scores tr").evaluate_all(
                "rows=>rows.map(r=>Array.from(r.cells,x=>x.textContent).slice(1))"
            )
            for m, stats in zip(
                ("stock", "interdict", "random", "qwen", "dissent"), data, strict=True
            ):
                x = (
                    summary["models"][m][group]
                    if t == "reply"
                    else summary["assignment"][m][group][t]
                )
                assert stats == [
                    str(x["right"] - x["unknown_right"]) + "/48",
                    str(x["unknown_right"]) + "/24",
                    str(len(x["complete"])) + "/12",
                ]
        for t in ("interdict", "random", "dissent", "stockNames", "qwenNames"):
            page.select_option("#change", t)
            for btn in ("#nextGain", "#nextLoss"):
                if page.is_enabled(btn):
                    page.click(btn)
                    expect(page.locator("#go")).to_be_visible()
                    assert page.locator("#go").get_attribute("href")[6:] in qs
    for k in ("conflict", "all", "qualified", "seals", "names"):
        page.select_option("#subset", k)
        assert page.locator("#hist button").count() == 36
        if k == "qualified":
            assert page.locator("#pair option").count() == summary["transfer"]["n"]
        for layer in (0, 22, 23, 35):
            page.locator("#hist button").nth(layer).evaluate("e=>e.click()")
            expect(page.locator("#layerValue")).to_have_text(str(layer))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    expect(page.locator("#command")).to_contain_text("local.py run")
    page.click("#adapt")
    expect(page.locator("#command")).to_contain_text("--against base.jsonl")
    page.click("#example")
    expect(page.locator("#personal tr")).to_have_count(4)
    pair = [root / "qwen.jsonl", root / "dissent.jsonl"]
    page.locator("#files").set_input_files(pair)
    expect(page.locator("#status")).to_contain_text("dissent.jsonl")
    assert page.locator("#mineKey option").count() == 144
    for f in extra:
        page.locator("#files").set_input_files(f)
        expect(page.locator("#status")).to_contain_text(f.name)
        assert page.locator("#mineKey option").count() == len(r.lines(f))

    def record(lines):
        return {
            "name": "demo.jsonl",
            "mimeType": "text/plain",
            "buffer": "".join(p.compact(x) + "\n" for x in lines).encode(),
        }

    rows = r.lines(pair[0])
    rows[0]["text"] = "<strong>Example</strong>"
    rows[0]["finish"] = "stop"
    page.locator("#files").set_input_files(record(rows[:24]))
    expect(page.locator("#mineText")).to_contain_text("<strong>Example</strong>")
    assert page.locator("#mineText strong").count() == 0
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    for files in (
        [record(rows[:23])],
        [record(rows[:24]), record(rows[24:48])],
        [record(rows[:23] + [rows[0]])],
        [record([{**rows[0], "prompt_sha": "0" * 64}, *rows[1:24]])],
    ):
        page.locator("#files").set_input_files(files)
        expect(page.locator("#status")).to_contain_text("Choose one")
        assert (
            page.locator("#mine").is_hidden()
            and not page.locator("#personal tr").count()
        )
        page.click("#example")
    page.click("#clear")
    assert page.locator("#mine").is_hidden()
    key = "exit/plain/names/last/2"
    page.goto(home + "#case/" + key)
    expect(page.locator("#prompt")).to_have_text(qs[key]["prompt"])
    assert not problems, problems
    print(
        page.viewport_size["width"],
        "verified 768 primary replies, 192 reversal checks, transfers, comparisons, local files and no external traffic",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=p.HERE)
    cli.add_argument("--extra", nargs="*", type=Path, default=[])
    args = cli.parse_args()
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for w in (320, 390, 1100):
            page = browser.new_page(viewport={"width": w, "height": 920}, offline=True)
            check_page(page, args.root.resolve(), [f.resolve() for f in args.extra])
            page.close()
        browser.close()
