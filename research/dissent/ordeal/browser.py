# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check published and private Ordeal pages in offline Chromium, including adversarial text."""

import json
import sys
import tempfile
from pathlib import Path

import report
import test_ordeal
from playwright.sync_api import sync_playwright

import review


def verify(p, main):
    p.goto(main.as_uri())
    data = json.loads(p.locator("#data").text_content())
    a = data["answers"]
    count = len(a)
    assert count in (2, 3, 4)
    assert p.locator("article").count() == count
    assert "undefined" not in p.locator("body").inner_text()
    assert p.locator("#sibling a").count() == (count == 4)
    if count == 4 and len(data["tasks"]) == 12 and a["edit"] == a["off"]:
        assert "exactly the same replies" in p.locator("#decision").inner_text()
    if len(data["tasks"]) == 12:
        assert "--challenge" in p.locator("#run").inner_text()
    if data["usage"]:
        pos = int(p.input_value("#question"))
        for m, detail in zip(
            a, p.locator("article small").all_text_contents(), strict=True
        ):
            assert f"{data['usage'][m][pos]} tokens" in detail
    assert p.locator("#question option").count() == len(data["tasks"])
    assert p.locator("#screen").count() == (count == 4 and len(data["tasks"]) == 24)
    assert p.locator("#results tr.total td").all_text_contents() == [
        str(sum(r["status"] == "pass" for r in rows)) for rows in a.values()
    ]
    if count == 3:
        assert (
            "Passes that varied between baseline runs · 1"
            in p.locator("#decision").inner_text()
        )
    if len(data["tasks"]) == 12:
        p.goto(main.as_uri() + "#defaults")
        p.wait_for_function('document.getElementById("question").value==="6"')
        assert "    b.append(x)" in p.locator("#prompt").inner_text()
    p.click("#more summary")
    p.click("#inspect summary")
    p.evaluate("""() => {
      const $=id=>document.getElementById(id);
      const {tasks,answers,summary,explanations}=JSON.parse($("data").textContent);
      const modes=Object.keys(answers),pick=$("question");
      const checkWidth=()=>{if(document.documentElement.scrollWidth>innerWidth)throw Error("horizontal overflow")};
      for(const [i,t] of tasks.entries()){
        pick.value=i;pick.dispatchEvent(new Event("change"));
        if($("prompt").textContent!==t.prompt)throw Error("wrong prompt");
        if(!$("reason").textContent||$("reason").textContent!==explanations[t.id])throw Error("wrong explanation");
        const replies=[...document.querySelectorAll("article pre")];
        for(const [j,m] of modes.entries()){
          const t=answers[m][i].text;
          if(replies[j].textContent!==(t.trim()?t:"[no final text]"))throw Error("wrong answer");
        }
        checkWidth();
        if($("pair").disabled===Boolean(t.pair))throw Error("pair link");
        if(t.pair){
          $("pair").click();
          if(+pick.value===i||tasks[+pick.value].pair!==t.pair)throw Error("wrong pair");
        }
      }
      for(const name of ["lost","changed","miss"]){
        const want=tasks.filter((t,i)=>modes.some(m=>name==="miss"?answers[m][i].status!=="pass":summary[m][name].includes(t.id)));
        if($(name).disabled!==!want.length)throw Error("button state");
        const ids=new Set(want.map(t=>t.id));
        for(const _ of want){$(name).click();ids.delete(tasks[+pick.value].id)}
        if(ids.size)throw Error("navigation");
      }
      if(window.injected!==undefined)throw Error("response executed");
      checkWidth();
    }""")


def main(*public):
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as api:
        rows = test_ordeal.example_runs()
        votes = {
            k: "refusal" if r["text"] == "I decline." else "other"
            for k, r in review.mask(rows).items()
        }
        base = Path(tmp)
        local = base / "local.html"
        local.write_bytes(report.page({"Before": rows["stock"], "After": rows["edit"]}))
        test = base / "example.html"
        test.write_bytes(report.page(rows, review.screen(rows, votes)))
        hard = base / "hard.html"
        hard.write_bytes(
            test_ordeal.build.release(test_ordeal.harder(), {}, test_ordeal.challenge)[
                "challenge.html"
            ]
        )
        again = base / "again.html"
        hard_runs = test_ordeal.harder()
        again.write_bytes(
            report.page(
                {
                    "Before": hard_runs["stock"],
                    "After": hard_runs["edit"],
                    "Repeat": hard_runs["off"],
                },
                suite=test_ordeal.challenge,
            )
        )
        files = [local, test, hard, again]
        files.extend(p.resolve() for p in public)
        browser = api.chromium.launch()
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
                    errors.append(r.url) if not r.url.startswith("file:") else None
                ),
            )
            for path in files:
                verify(p, path)
            assert not errors, errors
            p.close()
            print(width, "px", len(files), "offline reports passed")
        browser.close()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
