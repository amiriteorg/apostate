# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the actual offline page and check each displayed record against the public data."""

import argparse
import json
from pathlib import Path

import litany as l
import measure
from playwright.sync_api import sync_playwright


def download(page, selector):
    with page.expect_download() as job:
        page.locator(selector).click()
    return [json.loads(v) for v in job.value.path().read_bytes().splitlines()]


def check_page(page, root):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            errors.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    home = (root / "index.html").as_uri()
    page.goto(home)
    assert not errors, errors
    assert page.locator("#grid button").count() == 12
    assert page.locator("#both tr").count() == 4
    page.click("#inspect")
    assert page.locator("#matrixBody tr").count() == 6
    assert page.locator("#odds td").count() == 8
    for tr in page.locator("#odds tr").all():
        assert (
            abs(100 - sum(float(x[:-1]) for x in tr.locator("td").all_text_contents()))
            < 0.21
        )
    page.click("#next")
    link = page.get_attribute("#link", "href")
    evidence = page.text_content("#raw")
    page.click("#reverse")
    assert evidence != page.text_content("#raw")
    page.goto(home + link)
    assert page.text_content("#raw") == evidence
    page.select_option("#focus", "smol")
    page.select_option("#measure", "2")
    page.locator("#layout button").nth(7).click()
    assert (
        page.input_value("#variant") == "comma-svr"
        and page.input_value("#model") == "smol"
    )
    page.select_option("#case", "park")
    page.select_option("#person", "2")
    page.select_option("#change", "punctuation")
    assert page.locator("#variant option").count() == 2
    page.select_option("#variant", "prose-pipe")
    assert " | The" in page.text_content("#before")
    page.click("#inspect")
    data = page.evaluate(r"""() => {
      const out={};
      for(const m of models){
        for(const [type,groups]of Object.entries(votes)){
          if(type==="separator")continue;
          for(const [a,b]of groups)for(const k of Object.keys(db.cases)){
            select(m,type,a,k);
            const [one,two]=$("raw").textContent.split("\n\n——\n\n");
            for(const [id,s]of [[a,one],[b,two]]){
              const [q,y]=s.split("\n\nReply · ");
              out[m+"/"+id+"/"+k]=[q,JSON.parse(y)]
            }
          }
        }
      }
      return out
    }""")
    expected = {
        x["model"] + "/" + x["id"]: [x["prompt"], x["text"]]
        for x in map(json.loads, (root / "answers.jsonl").read_bytes().splitlines())
    }
    assert len(data) == 2880 and data == expected
    page.select_option("#encoder", "qwen")
    page.select_option("#request", "Abbey/0")
    assert "Grove ×" in page.text_content("#choices")
    page.click("#loss")
    assert page.input_value("#request") == "Ember/3"
    link = page.get_attribute("#searchLink", "href")
    page.click("#win")
    assert page.input_value("#request") != "Ember/3"
    page.goto(home + link)
    assert page.input_value("#request") == "Ember/3"
    page.select_option("#encoder", "concordance")
    assert page.is_disabled("#loss")
    rankings = page.evaluate("""() => {
      const out={};
      for (const [m,tests] of Object.entries(db.trials))for (const id of Object.keys(tests)){
        $("encoder").value=m;$("request").value=id;archive();
        out[m+"/"+id]=[$("query").textContent,$("foil").textContent,...[...$("choices").rows].slice(1).map(row=>[...row.cells].slice(1).map(c=>c.textContent))];
      }
      return out
    }""")
    for x in map(json.loads, (root / "transfer.jsonl").read_bytes().splitlines()):
        actual = rankings[x["encoder"] + "/" + x["target"]]
        assert actual[:2] == [x["query"], "Opposite · " + x["opposite"]]
        for rule, cells in zip(
            ("ordinary", "global", "shortlist"), actual[2:], strict=True
        ):
            company, num = x[rule].split("/")
            assert [v.removesuffix(" ×") for v in cells] == [
                company,
                "On" if int(num) & 2 else "Off",
                "On" if int(num) & 1 else "Off",
            ]
            assert any("×" in v for v in cells) != x[rule + "_right"]
    page.locator("#write summary").click()
    for example in (True, False):
        if not example:
            page.fill("#r", 'Titre = "L’été"')
            page.fill("#s", "Réponse = ありがとう")
            page.fill("#truth", "ありがとう")
        sample = download(page, "#save")
        if example:
            assert sample == l.lines("example.jsonl")
        assert download(page, "#prompts") == measure.tasks(measure.custom(sample))
    page.fill("#r", page.input_value("#s"))
    page.click("#save")
    assert "distinct" in page.text_content("#notice")
    page.goto(home + "#pair/muse/bogus/foo")
    page.evaluate("document.querySelectorAll('details').forEach(el=>el.open=true)")
    for width in (320, 390, 1100):
        page.set_viewport_size({"width": width, "height": 812})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width
        )
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=l.HERE)
    with sync_playwright() as api:
        browser = api.chromium.launch()
        try:
            page = browser.new_page(offline=True)
            page.set_default_timeout(5000)
            check_page(page, parser.parse_args().root.resolve())
        finally:
            browser.close()
    print(
        "Litany reader verified all prompts and replies, 96 searches, sharing, custom downloads and three widths."
    )
