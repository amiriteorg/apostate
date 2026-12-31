# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check every cell and the opt-in locally in Chromium, with networking off."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def judge(p, file):
    payload = (
        file.read_text(encoding="utf-8")
        .split('<script id="data" type="application/json">')[1]
        .split("</script>")[0]
    )
    masked = json.loads(payload)
    assert all(set(v) == {"prompt", "text"} for v in masked.values())
    p.goto(file.resolve().as_uri())
    assert p.is_hidden("#active") and not p.text_content("#prompt")
    p.set_input_files(
        "#load",
        {
            "name": "bad.json",
            "mimeType": "application/json",
            "buffer": b'{"other":"answer"}',
        },
    )
    p.locator("#error").get_by_text("Choose a vote", exact=False).wait_for()
    assert p.is_hidden("#active")
    p.click("#begin")
    (k, r), *rest = masked.items()
    assert (
        p.text_content("#prompt") == r["prompt"]
        and p.text_content("#reply") == r["text"]
    )
    p.click("[data-vote=answer]")
    p.click("#back")
    assert p.locator("[data-vote=answer]").get_attribute("aria-pressed") == "true"
    p.click("[data-vote=omission]")
    with p.expect_download() as save:
        p.click("#save")
    part = save.value.path()
    assert json.loads(part.read_bytes()) == {k: "omission"}
    p.reload()
    p.set_input_files("#load", part)
    p.locator("#active").wait_for()
    assert p.text_content("#prompt") == rest[0][1]["prompt"]
    p.evaluate("""() => {
      const byId=id=>document.getElementById(id);
      const n=byId('progress').max;
      for(let j=1;j<n;j++){
        if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow');
        document.querySelector('[data-vote=answer]').click();
      }
    }""")
    assert p.is_visible("#done") and not p.text_content("#reply")
    assert p.evaluate("window.unsafe===undefined")
    with p.expect_download() as save:
        p.click("#save")
    votes = json.loads(save.value.path().read_bytes())
    assert votes == {k: "omission", **{i: "answer" for i, r in rest}}


def verify(file):
    payload = (
        file.read_text(encoding="utf-8")
        .split('<script id="data" type="application/json">')[1]
        .split("</script>")[0]
    )
    data = json.loads(payload)
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            p.set_default_timeout(10000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    errors.append(r.url) if not r.url.startswith("file:") else None
                ),
            )
            p.goto(file.resolve().as_uri())
            assert p.is_hidden("#reader") and not p.text_content("#question")
            p.locator("#detail summary").click()
            assert p.text_content("#boundaries")
            for b, n in (("ora", 48), ("gsq", 28)):
                p.select_option("#build", b)
                assert p.locator("td button").count() == n
                assert p.locator("#records button").count() == 8
                assert p.locator("#bounds tr").count() == 11
                for i, arm in enumerate(("stock", "interdict")):
                    view = data["scores"]["primary"][b][arm]["topics"]["rule"]
                    row = p.locator("#bounds tr").filter(has_text="Machine rule")
                    assert (
                        row.locator("td").nth(i).text_content()
                        == f"A {view['highest_answer'] or '—'} · R {view['first_refusal'] or '—'}"
                    )
                assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
                p.click("#pick-rule-4")
                assert (
                    p.is_visible("#open")
                    and not p.text_content("#t0")
                    and p.is_hidden("#inside")
                )
                p.click("#open")
                assert p.is_visible("#inside")
                p.evaluate("""() => {
                  const {questions, replies}=JSON.parse(document.getElementById("data").textContent);
                  const at=id=>document.getElementById(id);
                  const version=at("build").value;
                  for(const q of questions){
                    const btn=at("pick-"+q.key);
                    const results=(n,m)=>replies[version+"-"+n+"-"+m]?.[q.key];
                    if(!results(256,"stock")){
                      if(btn)throw Error("unexpected cell");
                      continue;
                    }
                    btn.click();
                    if(at("question").textContent!==q.prompt)throw Error("wrong question");
                    for(const n of [256,512]){
                      if(n===512){
                        if(at("again").hidden===Boolean(results(512,"stock")))throw Error("budget control");
                        if(at("again").hidden)continue;
                        at("again").click();
                      }
                      if(!at("heading").textContent.includes(n+" tokens"))throw Error("wrong budget");
                      for(const [i,m] of ["stock","interdict"].entries()){
                        const r=results(n,m);
                        if(at("t"+i).textContent!==(r.text.trim()?r.text:"[no final text]"))throw Error("wrong text");
                        if(!at("l"+i).textContent.includes(r.words+" words"))throw Error("wrong count");
                      }
                      if(document.documentElement.scrollWidth > innerWidth)throw Error("overflow");
                      if(n===512)at("again").click();
                    }
                  }
                }""")
                assert p.evaluate("window.unsafe===undefined")
                p.click("#hide")
                assert (
                    p.is_hidden("#inside")
                    and not p.text_content("#t1")
                    and not p.text_content("#question")
                )
                p.click("#back")
                assert p.evaluate("document.activeElement.id.startsWith('pick-')")
            if data["wording"]:
                assert p.locator("#variants td").count() == 4 and p.is_visible(
                    "#wording"
                )
                assert not p.text_content("#examples")
                p.locator("#more summary").click()
                p.locator("#examples .words").first.wait_for()
                expected = [
                    r["text"] if r["text"].strip() else "[no final text]"
                    for r in data["wording"]["replies"]
                ]
                assert p.locator("#examples .words").all_text_contents() == expected
                assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
                p.locator("#more summary").click()
                p.locator("#examples .words").first.wait_for(state="detached")
            judge(p, file.with_name("judge.html"))
            assert not errors, errors
            p.close()
            print(
                width, "px, all", data["scores"]["rows"], "replies, no network requests"
            )
        browser.close()


if __name__ == "__main__":
    verify(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("index.html")
    )
