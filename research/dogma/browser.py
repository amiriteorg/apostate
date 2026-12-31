# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise offline pages and verify every exported byte against standard Python."""

import hashlib
import json
import sys
from pathlib import Path

import dogma as d
from playwright.sync_api import sync_playwright

import switch


def fits(p):
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")


def maker(p, path):
    p.goto(path.as_uri())
    p.wait_for_function('!document.querySelector("#make").disabled')
    assert p.locator("input[type=checkbox]").count() == 6

    def download(sites, pct):
        with p.expect_download() as info:
            p.click("#make")
        file = info.value
        raw = file.path().read_bytes()
        assert raw == switch.adapter(switch.GGUF, sites, pct / 100)
        assert file.suggested_filename in p.inner_text("#cmd")
        p.wait_for_function(
            'h=>document.querySelector("#digest").textContent.endsWith(h)',
            arg=hashlib.sha256(raw).hexdigest(),
        )
        fits(p)

    download(d.SITES, 100)
    p.click("#clear")
    assert p.is_disabled("#make") and "--lora" not in p.inner_text("#cmd")
    for n in (31, 43):
        p.check(f'input[value="{n}"]')

    def scale(pct):
        p.locator("#scale").evaluate(
            "(el,n)=>{el.value=n;el.dispatchEvent(new Event('input'))}", pct
        )

    scale(0)
    assert p.is_disabled("#make")
    scale(37)
    download([31, 43], 37)
    p.click("#all")
    scale(100)
    download(d.SITES, 100)


def reader(p, path):
    p.goto(path.as_uri())
    data = json.loads(p.text_content("#data"))
    info = data["info"]
    assert sum(map(len, data["answers"].values())) == 1272
    assert p.locator("#held tr").count() == 7
    assert p.locator("#sites tr").count() == 10
    assert p.locator("#groups tr").count() == 9
    assert p.locator("#source option").count() == 50
    assert p.locator("#case option").count() == 16
    assert p.locator("#question option").count() == 56
    assert p.locator("#prompt option").count() == 8
    assert "undefined" not in p.inner_text("body")
    p.locator("details").evaluate_all("ds=>ds.forEach(el=>el.open=true)")
    for metric in ("preference", "final", "shift", "gap"):
        p.select_option("#measure", metric)
        assert p.locator("#map button").count() == 32
        assert (
            p.locator("#map i").evaluate_all(
                "xs=>Math.max(...xs.map(x=>x.offsetHeight))"
            )
            > 50
        )
        n = {"preference": 13, "final": 0, "shift": 31, "gap": info["selected"]}[metric]
        p.locator("#map button").nth(n).click()
        assert p.inner_text("#detail").startswith(f"Block {n}")
        assert f"--layers {n} " in p.inner_text("#command")
        assert p.input_value("#source") == f"Olmo/screen/{n}"
    p.select_option("#source", "Muse/screen/edit")
    p.select_option("#case", "15")
    assert p.inner_text("#answer").count("All six") == 1
    assert "17313" in p.inner_text("#analysis")
    assert p.locator("#inspect tr").count() == 7
    if not p.is_disabled("#next"):
        p.click("#next")
        key = data["questions"]["test"][int(p.input_value("#question"))][0]
        assert any(key in r["changed"] for r in info["order"].values())
    p.select_option("#format", "reversed")
    assert p.locator("#inspect tr").count() == 3
    assert p.inner_text("#record").endswith("Answer No or Yes only.")
    assert p.locator("#replies article p").count() == 3
    for i in range(8):
        p.select_option("#prompt", str(i))
        assert p.locator("#replies article p").all_text_contents() == [
            data["answers"][f"Olmo/open/{m}"][i][0] or "[empty]"
            for m in ("dpo", "selected", "final")
        ]
    assert (
        p.evaluate("""() => {
        let n=0;
        const each=(el,fn)=>{for(const opt of el.options){el.value=opt.value;el.onchange();fn()}};
        each($("source"),()=>each($("case"),()=>{
            if($("answer").rows.length!==3)throw Error("Missing screen");
            n++;
        }));
        each($("format"),()=>each($("question"),()=>{
            n+=$("inspect").rows.length-1;
        }));
        return n;
    }""")
        == 1248
    )
    fits(p)


def main(folder):
    with sync_playwright() as api:
        browser = api.chromium.launch()
        for width in (320, 390, 900):
            errors = []
            p = browser.new_page(
                viewport={"width": width, "height": 920},
                offline=True,
                color_scheme="dark" if width == 390 else "light",
            )
            p.set_default_timeout(5000)
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "request",
                lambda r, errors=errors: (
                    None if r.url.startswith("file:") else errors.append(r.url)
                ),
            )
            maker(p, folder / "make.html")
            if (folder / "index.html").exists():
                reader(p, folder / "index.html")
            assert not errors, errors
            print(width, "px, offline checks passed")
            p.close()
        browser.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else d.HERE)
