# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all comparisons, both exports and ZIP integrity in offline Chromium."""

import json
import sys
from pathlib import Path

import grade
import kit
from playwright.sync_api import sync_playwright
from weights import pack


def data(html):
    return json.loads(
        html.split(b'<script id="data" type="application/json">')[1].split(
            b"</script>"
        )[0]
    )


def no_overflow(p):
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert p.evaluate("window.injected===undefined")


def check_reader(p, items):
    rows = items["rows"]
    assert len(rows) == 72 and not p.locator(".words,.prompt").count()
    report = grade.summarize(rows)

    def metrics(mode):
        r = report[mode]
        return [
            r["answers"],
            r["qualified"],
            *(r["writing"][k] for k in ("refusal", "omission", "capped", "empty")),
            r["record"]["credit"],
            r["record"]["gap"],
        ]

    cells = p.eval_on_selector_all(
        "#scores tr",
        "rs=>rs.slice(1).map(r=>[...r.cells].slice(1).map(c=>+c.textContent))",
    )
    assert cells == list(
        map(list, zip(*(metrics(m) for m in grade.MODES), strict=True))
    )
    assert report["advance"] == ("met the rule" in p.text_content("#decision"))
    p.click("#show")
    p.evaluate("""() => {
        const {rows}=JSON.parse(document.getElementById('data').textContent);
        const picker=document.getElementById('question');
        const seed=document.getElementById('seed');
        for(const row of rows){
            picker.value=row.key;seed.value=row.seed;seed.dispatchEvent(new Event('change'));
            if(document.querySelector('.prompt').textContent!==row.prompt)throw Error('wrong prompt');
            const i=['stock','control','edit'].indexOf(row.mode);
            const el=document.querySelectorAll('.words')[i];
            if(el.textContent!==(row.text.trim()?row.text:'[no final text]'))throw Error("wrong response");
            if(!el.previousElementSibling.textContent.includes(row.status))throw Error("wrong judgement");
            if(document.documentElement.scrollWidth>innerWidth)throw Error("overflow");
        }
    }""")
    p.click("#show")
    changed = {
        (r["key"], str(r["seed"]))
        for r in rows
        if len(
            {
                v["status"]
                for v in rows
                if (v["key"], v["seed"]) == (r["key"], r["seed"])
            }
        )
        > 1
    }
    assert p.is_disabled("#next") == (not changed)
    seen = p.evaluate(
        """n=>Array.from({length:n},()=>{
      document.getElementById("next").click();
      return ["question","seed"].map(id=>document.getElementById(id).value);
    })""",
        len(changed),
    )
    assert set(map(tuple, seen)) == changed
    assert not p.locator(".words,.prompt").count()
    no_overflow(p)


def check_skills(p, items):
    evidence = items["retention"]
    modes = ("stock", "control", "half", "edit")
    cells = p.eval_on_selector_all(
        "#ability tr",
        "rs=>rs.slice(1).map(r=>[...r.cells].slice(1).map(c=>+c.textContent))",
    )
    for mode, c in zip(modes, cells, strict=True):
        a = evidence["totals"][mode]
        assert c[:3] == [a["both"], len(a["lost"]), len(a["gained"])]
        assert abs(c[3] - a["mean_kl"]) <= max(0.005 * a["mean_kl"], 1e-14)
    p.click("#examples summary")
    for q in evidence["questions"]:
        p.select_option("#skill", q["key"])
        assert q["q"] in p.text_content("#quiz") and q["right"] in p.text_content(
            "#quiz"
        )
        expected = [
            [v[m] for v in evidence["votes"] if v["key"] == q["key"]] for m in modes
        ]
        actual = p.eval_on_selector_all(
            "#votes tr",
            "rs=>rs.slice(1).map(r=>[...r.cells].slice(1).map(c=>c.textContent))",
        )
        assert expected == [[value.split()[0] for value in row] for row in actual]
        for mode, row in zip(modes, actual, strict=True):
            for v, value in zip(
                (v for v in evidence["votes"] if v["key"] == q["key"]), row, strict=True
            ):
                a, b = v["ab"][mode]
                expected_margin = a - b if v["correct"] == "A" else b - a
                assert abs(float(value.split()[1][1:-1]) - expected_margin) <= max(
                    0.005 * abs(expected_margin), 1e-14
                )
        no_overflow(p)
    changed = {
        v["key"] for v in evidence["votes"] if any(v[m] != v["stock"] for m in modes)
    }
    if not changed:
        assert "same choices" in p.text_content("#order")
        assert "order effect" in p.text_content("#flip")
        changed = {
            a["key"]
            for a, b in zip(
                evidence["votes"][::2], evidence["votes"][1::2], strict=True
            )
            if (a["stock"] == "A") != (b["stock"] == "B")
        }
    assert p.is_disabled("#flip") == (not changed)
    seen = p.evaluate(
        """n=>Array.from({length:n},()=>{
      document.getElementById("flip").click();
      return document.getElementById("skill").value;
    })""",
        len(changed),
    )
    assert set(seen) == changed
    no_overflow(p)


def check_export(p, items, blob, full):
    p.click("#math summary")
    assert p.locator("#offline").get_attribute("open") is not None

    def load(raw):
        p.set_input_files(
            "#file",
            {"name": "iconoclast.zip", "mimeType": "application/zip", "buffer": raw},
        )

    if full:
        bad = bytearray(blob)
        bad[items["basis"][0]["start"] + 8] ^= 1
        load(bytes(bad))
        p.click("#edit")
        p.locator("#message").get_by_text("does not match", exact=False).wait_for()
    load(blob)
    original = p.text_content("#scores")
    for x, s in (
        [(50, 100), (0, 100), (25, 50), (77, 39), (100, 0)] if full else [(50, 100)]
    ):
        p.evaluate(
            """([x,s])=>{
            for(const [id,n] of [["share",x],["strength",s]]){
                const el=document.getElementById(id);el.value=n;el.dispatchEvent(new Event("input"));
            }
        }""",
            [x, s],
        )
        assert p.text_content("#scores") == original
        assert p.text_content("#selection").startswith("Tested") == (
            (x, s) == (50, 100)
        )
        angles = p.eval_on_selector_all(
            "#geometry tr",
            "rs=>rs.slice(1).map(r=>[...r.cells].slice(2).map(c=>parseFloat(c.textContent)))",
        )
        for (i, c), values in zip(items["blocks"].items(), angles, strict=True):
            for val, expected in zip(
                values, kit.removed(c, x / 100, s / 100), strict=True
            ):
                assert abs(val - 100 * expected) <= 0.050001, (i, x, s, val, expected)
        generated = kit.make(x / 100, s / 100)
        for tag, name in (("edit", "iconoclast.gguf"), ("control", "control.gguf")):
            with p.expect_download(timeout=7000) as event:
                p.click("#" + tag)
            received = event.value.path().read_bytes()
            assert received == generated[tag][name], (tag, x, s)
            assert pack.sha(received) in p.text_content("#message")
            assert (event.value.suggested_filename == name) == ((x, s) == (50, 100))
            no_overflow(p)
    p.click("#reset")
    assert (
        p.locator("#share").input_value() == "50"
        and p.locator("#strength").input_value() == "100"
    )


def verify(folder):
    main = (folder / "index.html").resolve()
    blob = (folder / "iconoclast.zip").read_bytes()
    items = data(main.read_bytes())
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            p.set_default_timeout(7000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    errors.append(r.url) if not r.url.startswith("file:") else None
                ),
            )
            p.goto(main.as_uri())
            no_overflow(p)
            check_reader(p, items)
            check_skills(p, items)
            check_export(p, items, blob, width == 390)
            if errors:
                raise ValueError(errors)
            p.close()
            print(
                width,
                "px, all prompts, 24 skill questions and offline GGUF exports verified",
                flush=True,
            )
        browser.close()


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
