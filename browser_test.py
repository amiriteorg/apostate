"""Run from this directory with Playwright and its Chromium headless shell."""

import json
import re
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

import authority
import diagnose
import dial
import dial_reader
import either
import long_study
import mixed
import mixed_study
import neutral_report
import neutral_study
import opinion
import opinion_report
import opposite
import opposite_reader
import personal
import repair_study
import review_pack
import review_reader
import shift
import speaker_report
import speaker_study
import style
import test_dial
import test_review_pack
import uncertainty_report
import uncertainty_study
import unresolved
import verdict_report
import verdict_study
from audit import audit


def check_notes(p, width):
    """Run local search on paste, files and the example, including hostile markup."""
    from research.passages import search

    urls = []

    def record(req):
        urls.append(req.url)

    p.on("request", record)
    path = Path("research/passages/search.html").resolve().as_uri()
    p.goto(path)
    p.click("#example")
    assert p.locator("article h2").all_text_contents() == ["Notes:3-4", "Notes:1-1"]
    assert p.locator("article").first.locator("mark").count() == 3
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    p.click("#clear")
    p.fill("#notes", "Before\n\nExact <script>alert('x')</script> notes.")
    p.fill("#query", "exact")
    p.press("#query", "Enter")
    assert (
        "<script>" in p.inner_text("#hits") and p.locator("#hits script").count() == 0
    )
    p.click("#example")
    assert "Before" in p.input_value("#notes")
    p.click("#clear")
    p.set_input_files(
        "#files",
        [
            {
                "name": "b.txt",
                "mimeType": "text/plain",
                "buffer": b"tea\n\norange pear",
            },
            {
                "name": "a.md",
                "mimeType": "text/markdown",
                "buffer": b"Orange orange\r\npear.\r\n \r\npear",
            },
        ],
    )
    p.fill("#query", "orange pear")
    p.click("#go")
    p.wait_for_selector("article")
    assert p.locator("article h2").all_text_contents() == [
        "a.md:1-2",
        "b.txt:3-3",
        "a.md:4-4",
    ]
    p.select_option("#scope", "1")
    assert p.locator("article").count() == 0
    p.click("#go")
    p.wait_for_selector("article")
    assert p.locator("article h2").all_text_contents() == ["a.md:1-2", "a.md:4-4"]
    assert "1 of 2 files" in p.inner_text("#status")
    p.set_input_files(
        "#files",
        [
            {
                "name": "ocean.md",
                "mimeType": "text/markdown",
                "buffer": b"Blue\n\nGreen",
            },
            {
                "name": "grass.md",
                "mimeType": "text/markdown",
                "buffer": b"Yellow\n\nGreen ocean",
            },
        ],
    )
    p.fill("#query", "green")
    p.click("#go")
    p.wait_for_selector("article")
    assert "Searched all files" in p.inner_text("#status")
    assert p.locator("article").count() == 2
    p.fill("#query", "ocean green")
    p.click("#go")
    p.wait_for_selector("article")
    assert p.locator("article h2").all_text_contents() == ["ocean.md:3-3"]
    p.select_option("#scope", "0")
    p.fill("#query", "nowhere")
    p.click("#go")
    p.wait_for_function(
        "() => document.getElementById('status').textContent==='No matching words.'"
    )
    p.click("#clear")
    assert p.evaluate("files.files.length===0 && notes.value==='' && query.value===''")
    p.set_input_files(
        "#files",
        [
            {
                "name": str(i) + ".txt",
                "mimeType": "text/plain",
                "buffer": (b"orchard" if i < 5 else b"log\n\npear pear pear"),
            }
            for i in range(6)
        ],
    )
    p.fill("#query", "orchard pear")
    p.select_option("#scope", "5")
    assert not p.is_checked("#outside")
    p.click("#go")
    p.wait_for_selector("article")
    original = p.locator("article h2").all_text_contents()
    assert len(original) == 5 and all("Outside" not in name for name in original)
    p.check("#outside")
    p.click("#go")
    p.wait_for_selector("article")
    assert p.locator("article h2").all_text_contents() == original[:4] + [
        "Outside shortlist · 5.txt:3-3"
    ]
    assert p.locator("article").last.locator("mark").count() == 3
    p.click("#clear")
    assert not p.is_checked("#outside") and not p.is_visible("#hint")
    docs = ["abc xyz", "abc", "xyz xyz xyz", "xyz", "other", "abc", "NLP training"]
    for q in ["abc xyz", "xyz", "xyz Abc ABC", "NLP", "missing"]:
        found = p.evaluate(
            """([texts,q])=>best(texts.map((text,i)=>({text,i})),new Set(fold(q).match(word)||[])).map(r=>r.i)""",
            [docs, q],
        )
        assert found == search.lookup(docs)(q, 5)
    assert not [url for url in urls if not url.startswith("file:")], urls
    p.remove_listener("request", record)
    print(width, "offline note search, private input, file locations and clear passed")


def check_models(p, width):
    """Compare every offline search and generation with the raw run files."""
    from research.embed import records, transfer

    def load(name):
        return json.loads((Path("research") / name).read_bytes())

    requests = []

    def record(req):
        requests.append(req.url)

    p.on("request", record)
    p.goto(Path("research/forge/index.html").resolve().as_uri())
    assert p.inner_text("#gold") == "2010"
    assert p.locator("#answers dd").all_inner_texts()[1] == "2010"
    p.click("#change")
    assert p.input_value("#n") == "115"
    p.click("#change")
    assert p.input_value("#n") == "54"
    for key in ("q4", "q8", "mac"):
        p.select_option("#model", key)
        if key == "mac":
            saved = load("forge/mac.json")["runs"]
            groups = [
                {
                    arm: [
                        {"text": t, "stop": i not in saved["cut"][arm]}
                        for i, t in enumerate(saved[arm])
                    ]
                    for arm in ("base", "instruction")
                }
            ]
        else:
            saved = load(f"forge/{key}/replies.json")
            hist = load(f"forge/{key}/history.json")
            groups = [
                {**saved["runs"], "merged": load(f"forge/{key}/merged.json")["runs"]},
                {**saved["earlier"], "merged": hist["catalog"]},
                {**hist["runs"], "merged": hist["merged"]},
            ]
        expected = []
        for group in groups:
            arms = [
                k
                for k in (
                    "base",
                    "adapter",
                    "merged",
                    "instruction",
                    "zero",
                    "random",
                    "restored",
                )
                if k in group
            ]
            expected.extend(
                [
                    [r["text"] or "(empty)" for r in replies]
                    for replies in zip(*(group[k] for k in arms), strict=True)
                ]
            )
        results = p.evaluate("""() => Array.from({length:Number(el('count').textContent)},(_,i)=>{
            show(i);return [Array.from(document.querySelectorAll('#answers dd'),e=>e.textContent),document.documentElement.scrollWidth]
        })""")
        assert [x for x, w in results] == expected
        assert max(w for x, w in results) <= width
    p.goto(Path("research/embed/index.html").resolve().as_uri())
    thresholds = load("embed/training.json")["thresholds"]
    fresh = load("embed/holdout.json")
    for collection, docs, saved in (
        ("new", transfer.transfer(), fresh),
        ("first", records.records("test"), load("embed/results.json")),
    ):
        p.select_option("#set", collection)
        if collection == "new":
            for id_, direction in (("loss", "lost"), ("gain", "gained")):
                p.click("#" + id_)
                idx = p.evaluate("i")
                assert (
                    idx
                    in fresh["summary"]["embed"]["zh" if idx >= 96 else "en"][direction]
                )
        p.select_option("#lang", "zh")
        p.check("#remove")
        assert "absent" in p.inner_text("#truth")
        for rule in ("global", "separate"):
            p.select_option("#policy", rule)
            for remove in (False, True):
                results = p.evaluate(
                    """remove=>{
                    el("remove").checked=remove;
                    return Array.from({length:192},(_,i)=>{
                        show(i);return [el("prompt").textContent,Array.from(document.querySelectorAll("#answers dd"),e=>e.firstChild.textContent),document.documentElement.scrollWidth]
                    })
                }""",
                    remove,
                )
                for i, (query, answers, w) in enumerate(results):
                    lang = "zh" if i >= 96 else "en"
                    assert query == docs[i % 96][lang] and w <= width
                    for k, answer in zip(
                        ("embed", "full", "prefix"), answers, strict=True
                    ):
                        row = saved["runs"][k]
                        score = row["missing_score" if remove else "score"][i]
                        idx = row["other" if remove else "hit"][i]
                        t = (
                            thresholds[k]
                            if rule == "global"
                            else fresh["summary"][k][lang]["cutoff"]
                        )
                        assert (
                            answer
                            == ("Returned " if score >= t else "Declined ")
                            + docs[idx]["text"]
                        )

    p.goto(Path("research/dissent/index.html").resolve().as_uri())
    p.click("#flip")
    assert p.input_value("#n") == "6" and p.inner_text("#gold") == "2022"
    assert p.inner_text("#ngold") == "2022"
    p.check("#remove")
    assert p.inner_text("#ngold") == "UNKNOWN"
    rows = load("forge/q27/report.json")["runs"]
    cases = load("forge/q27/questions.json")["cases"]
    checks = load("forge/q27/notes.json")
    docs = load("free/references.json")
    years = load("free/years.json")
    fields = ("base", "adapter", "instruction", "random", "zero", "restored")
    for reading in (False, True):
        results = p.evaluate(
            """reading=>{
            const values=id=>Array.from(el(id).querySelectorAll('dd'),e=>e.textContent);
            return Array.from({length:reading?16:32},(_,i)=>{
                el('remove').checked=i>=8;
                show(reading?(i%8)*2:i);
                return [el(reading?'context':'prompt').textContent,values(reading?'read':'answers'),values(reading?'nids':'ids'),el('reading').hidden,document.documentElement.scrollWidth];
            })
        }""",
            reading,
        )
        for i, (query, answers, ids, hidden, w) in enumerate(results):
            if reading:
                note = docs[checks["summary"]["top"][i]]
                assert query == "\n\n".join([checks["rule"], note, years[i % 8][2]])
            else:
                assert query == cases[i]["prompt"]
            assert hidden == (i >= 16) and w <= width
            for key, answer, seq in zip(
                fields[:2] if reading else fields, answers, ids, strict=True
            ):
                row = (checks if reading else rows)[key][i]
                assert answer == (row["text"] or "(empty)")
                assert seq == " ".join(map(str, row["ids"]))
    p.goto(Path("research/concordance/index.html").resolve().as_uri())
    assert p.input_value("#n") == "53" and "Martinis" in p.inner_text("#note")
    p.click("#remove")
    assert "Martinson" in p.inner_text("#note") and "substitute" in p.inner_text(
        "#decision"
    )
    p.check("#same")
    assert "Declined" in p.inner_text("#decision")
    p.fill("#cut", "1")
    assert p.inner_text("#total").startswith("0 correct")
    p.click("#reset")
    assert "251 of 256" in p.inner_text("#total")
    first = load("concordance/results.json")
    extra = load("concordance/second.json")
    for group in ("first", "second"):
        p.select_option("#group", group)
        for key in ("original", "compact", "trained"):
            p.select_option("#model", key)
            ranks = (
                first["runs"][key]["test"] if group == "first" else extra["runs"][key]
            )
            for strict in (False, True):
                p.set_checked("#same", strict)
                c = extra["summary"][group][key + ("_name" if strict else "")]
                expected = f"{c['hits']} correct · {c['unsupported']} substitutes · {c['paired']} of {len(ranks)} passed both checks"
                assert p.inner_text("#total") == expected
            rows = p.evaluate("""()=>group().questions.map((q,i)=>[false,true].map(m=>{
                show(i,m);
                return [q.line,el('score').textContent,el('note').textContent,el('source').href,document.documentElement.scrollWidth];
            }))""")
            assert len(rows) == len(ranks)
            names = load("concordance/people.json") + load(
                "concordance/economists.json"
            )
            for rank, pair in zip(ranks, rows, strict=True):
                for removed, (gold, text, note, source, w) in enumerate(pair):
                    n, score = next((k, v) for k, v in rank if not removed or k != gold)
                    assert text == f"Note {n} · Similarity {score:.5f}" and w <= width
                    person = names[(n - 1) // 2]
                    assert person[1] in note and str(person[2 + (n - 1) % 2]) in note
                    assert source.endswith("/" + str(person[0]))
    p.click("#coincidence")
    assert "Andrea Ghez" in p.inner_text("#prompt")
    assert p.inner_text("#edited") == "2020" and p.inner_text("#gold") == "UNKNOWN"
    answers = load("concordance/replies.json")["arms"]
    rows = p.evaluate("""()=>Array.from({length:128},(_,j)=>{
        replay(j%64,j>=64);
        return [el('gold').textContent,el('base').textContent,el('edited').textContent,
                el('rawBase').textContent,el('rawEdit').textContent,document.documentElement.scrollWidth];
    })""")
    for j, (gold, base, edited, a, b, w) in enumerate(rows):
        assert (gold == "UNKNOWN") == (j >= 64) and w <= width
        for key, text, ids in [("original", base, a), ("dissent", edited, b)]:
            row = answers[key][j]
            assert text == (row["text"] or "(empty)") and ids == " ".join(
                map(str, row["ids"])
            )
    print(width, "3,960 source searches and 256 readings passed")

    p.remove_listener("request", record)
    assert all(url.startswith("file:") for url in requests)
    print(
        width, "288 Schism comparisons, 1,536 searches and 224 Dissent replies passed"
    )


def check_free(p, width):
    """Match all saved answers and raw tokens in the offline reader."""
    from research.free import check, evidence, years

    path = Path("research/free/index.html").resolve().as_uri()
    urls = []

    def record(req):
        urls.append(req.url)

    p.on("request", record)
    p.goto(path)
    assert p.inner_text("#key") == "14"
    assert p.locator("#answers dd").all_inner_texts()[2] == "14"
    p.click("#next")
    assert p.input_value("#n") == "5"
    p.click("#prev")
    p.select_option("#test", "history")
    p.fill("#n", "3")
    p.press("#n", "Enter")
    p.locator("#n").blur()
    expect(p.locator("#key")).to_have_text("2022")
    assert p.locator("#answers dd").all_inner_texts()[2] == "2019"
    p.select_option("#test", "source")
    assert p.locator("#answers dd").all_inner_texts()[1] == "2022"
    assert not p.locator("#instruction").is_visible()
    p.goto(path + "#test=missing&n=11")
    expect(p.locator("#key")).to_have_text("UNKNOWN")
    assert p.locator("#answers dd").all_inner_texts()[1] == "1989"
    supplied = evidence.load()
    for test, source, n, offset in (
        ("catalog", check.load()[1], 48, 0),
        ("history", years.load()[1], 24, 0),
        ("source", supplied, 24, 0),
        ("missing", supplied, 24, 24),
    ):
        rows = p.evaluate(
            """([test,n])=>{
            const results=[];
            document.getElementById('test').value=test;
            for(let i=1;i<=n;i++){
                go(i);
                for(const e of document.querySelectorAll('details'))e.open=true;
                const read=id=>Array.from(document.querySelectorAll('#'+id+' dd'),e=>e.textContent);
                results.push([read('answers'),read('ids'),document.documentElement.scrollWidth]);
            }
            return results;
        }""",
            [test, n],
        )
        for i, (texts, ids, w) in enumerate(rows):
            answers = [r[i + offset] for r in source["runs"].values()]
            assert texts == [r["text"] or "(empty)" for r in answers]
            assert ids == [" ".join(map(str, r["ids"])) for r in answers]
            assert w <= width, (test, i, w, width)
    assert not [url for url in urls if not url.startswith("file:")], urls
    p.remove_listener("request", record)
    print(width, "120 Free comparisons and 432 token sequences passed")


def check_rescue(p, width):
    p.goto(Path("research/rescue/index.html").resolve().as_uri())
    for name, expected in [("fresh", 55), ("old", 31)]:
        group = p.locator("#" + name)
        group.locator(":scope > summary").click()
        assert group.locator("details").count() == expected
        group.locator("details").first.locator("summary").click()
        assert "Proposed fifth result" in group.inner_text()
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(width, "all outside-match gains, losses and unresolved cases passed")


def check_shortlist(p, width):
    """Check all shortlists and inspect individual misses, including saved links."""
    import shortlist_reader as reader

    data = reader.verify.load()
    urls = []

    def record(req):
        urls.append(req.url)

    p.on("request", record)
    path = (reader.HERE / "index.html").resolve().as_uri()
    p.goto(path)
    p.wait_for_selector("#viewer")
    p.click('a[href*="view=excluded"]')
    p.wait_for_function("() => document.querySelector('#filter').value==='excluded'")
    assert p.url.endswith("&q=37") and "dropped" in p.inner_text("#source")
    for group in ("complete", "fresh"):
        p.select_option("#group", group)
        for method in ("one", "twenty", "words5", "five"):
            p.select_option("#method", method)
            stats = data["summary"][group][method]
            assert p.locator("#scores tr[aria-current] td").all_text_contents() == [
                str(stats[k]) for k in ("retained", "top1", "top5", "top10")
            ]
            cutoff = reader.verify.WIDTH[method]
            for view, ids in {
                "lost": stats["lost"],
                "gained": stats["gained"],
                "excluded": [i for i in stats["lost"] if data["gate"][i][0] > cutoff],
                "reranked": [i for i in stats["lost"] if data["gate"][i][0] <= cutoff],
            }.items():
                if not ids:
                    assert p.locator(f'#filter option[value="{view}"]').count() == 0
                    continue
                p.select_option("#filter", view)
                assert p.inner_text("#which").startswith(f"1 of {len(ids)} ")
                assert p.url.endswith(f"&q={ids[0] + 1}")
                row = data["runs"][method][ids[0]]
                assert p.locator("#pair tr[aria-current] td").all_text_contents() == [
                    str(row[0] or "Dropped"),
                    str(row[1]),
                ]
                p.click("#prev")
                assert p.url.endswith(f"&q={ids[-1] + 1}")
                assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    url = p.url
    p.reload()
    p.wait_for_selector("#viewer")
    assert p.url == url
    p.select_option("#filter", "repeats")
    assert p.inner_text("#which").startswith("1 of 119 ")
    p.select_option("#filter", "missing")
    assert p.inner_text("#which").startswith("1 of 117 ")
    assert p.locator("#pair tbody td").all_text_contents()[::2] == [
        "Unscored",
        "Unscored",
    ]
    p.click("#read summary")
    p.set_input_files(
        "#file", {"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"}
    )
    p.wait_for_function(
        "() => document.getElementById('feedback').innerText.includes('original QASPER')"
    )
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not [url for url in urls if not url.startswith("file:")], urls
    p.remove_listener("request", record)
    print(
        width,
        "shortlists, document selection, paired gains, losses and unscored questions passed",
    )


def check_passages(p, width):
    """Inspect paired changes, unscored questions and persistent case links."""
    import passages_reader as reader

    report = reader.verify.load()
    p.goto((reader.HERE / "index.html").resolve().as_uri())
    p.wait_for_selector("#viewer")
    for group in ("all", "known", "papers"):
        p.select_option("#group", group)
        assert p.locator("#scores tbody tr").count() == len(report["scores"][group])
        for method, rows in report["changes"][group].items():
            p.select_option("#method", method)
            key = method + "_abstract" if group == "papers" else "fusion"
            expected = report["scores"][group][key]
            assert p.locator("#scores tr[aria-current] td").all_text_contents() == [
                str(expected[k]) for k in ("top1", "top5", "top10")
            ]
            for view, indices in rows.items():
                if not indices:
                    assert p.locator(f'#filter option[value="{view}"]').count() == 0
                    continue
                p.select_option("#filter", view)
                assert p.url.endswith(f"&q={indices[0] + 1}")
                assert p.inner_text("#which").startswith(f"1 of {len(indices)} ")
                p.click("#prev")
                url = p.url
                assert url.endswith(f"&q={indices[-1] + 1}")
                p.reload()
                p.wait_for_selector("#viewer")
                assert p.url == url
                p.click("#next")
                assert p.url.endswith(f"&q={indices[0] + 1}")
                assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    p.select_option("#group", "all")
    p.select_option("#filter", "missing")
    assert p.inner_text("#which").startswith("1 of 142 ")
    assert p.locator("#pair tbody td").all_text_contents()[::2] == [
        "Unscored",
        "Unscored",
    ]
    p.click("#read summary")
    p.set_input_files(
        "#file", {"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"}
    )
    p.wait_for_function(
        "() => document.getElementById('feedback').innerText.includes('original QASPER')"
    )
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(
        width,
        "passage ranks, paired losses, source links and unscored questions passed",
    )


def check_paper256(p, width):
    """Check summaries, source links, mobile widths and saved comparisons offline."""
    import paper256_reader as reader

    report = reader.verify.load()
    p.goto((reader.HERE / "index.html").resolve().as_uri())
    p.wait_for_selector("#viewer")
    assert p.locator("#scores tbody tr").count() == 6
    for group in ("author", "no_phrase", "keywords"):
        p.select_option("#group", group)
        metrics = report[group]["scores"]["int8"]
        assert p.locator("#scores tr[aria-current] td").all_text_contents() == [
            "256",
            *[str(metrics[k]) for k in ("top1", "top5", "top10")],
        ]
        for method in ("previous", "centered", "float"):
            p.select_option("#other", method)
            for view, indices in report[group]["changes"][method].items():
                if not indices:
                    assert p.locator(f'#filter option[value="{view}"]').count() == 0
                    continue
                p.select_option("#filter", view)
                assert p.url.endswith(f"&row={indices[0]}")
                assert p.inner_text("#example").startswith(f"1 of {len(indices)} ")
                p.click("#prev")
                assert p.url.endswith(f"&row={indices[-1]}")
                url = p.url
                p.reload()
                p.wait_for_selector("#viewer")
                assert url == p.url
                p.click("#next")
                assert p.url.endswith(f"&row={indices[0]}")
                assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert "/papers/" in p.get_attribute("#source", "href")
    p.select_option("#group", "author")
    p.select_option("#filter", "missing")
    for n in (1, 2):
        assert p.inner_text("#example").startswith(f"{n} of 2 ")
        assert p.locator("#pair tbody td").all_text_contents()[::2] == [
            "Missing",
            "Missing",
        ]
        assert "?row=" in p.get_attribute("#source", "href")
        p.click("#next")
    p.click("#use summary")
    assert p.locator("#use pre").first.is_visible()
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(width, "Paper-256 selection, gains, losses and missing sources passed")


def check_paper(p, width):
    """Compare first results, move among losses and filter titles with no network."""
    import paper_reader

    p.goto((paper_reader.HERE / "index.html").resolve().as_uri())
    p.wait_for_selector("#viewer")
    assert p.locator("#results tr[aria-current] td").all_text_contents() == [
        "58",
        "78",
        "90",
    ]
    assert p.input_value("#filter") == "lost"
    assert p.inner_text("#query").startswith("1 of 2")
    assert p.get_attribute("#key", "href") == p.get_attribute("#match", "href")
    p.click("#next")
    url = p.url
    p.reload()
    p.wait_for_selector("#viewer")
    assert p.url == url and p.inner_text("#query").startswith("2 of 2")
    p.select_option("#filter", "gained")
    assert p.inner_text("#query").startswith("1 of 6")
    assert p.get_attribute("#key", "href") == p.get_attribute("#top", "href")
    p.select_option("#method", "full")
    assert p.inner_text("#other").startswith("Full 768")
    p.click("a[href='#titles']")
    p.fill("#find", "zzzzzzzzzz")
    assert p.inner_text("#count") == "Showing 0 of 0 matches"
    p.fill("#find", "model")
    assert p.locator("#list li").count() == 10
    p.click("#more")
    assert p.locator("#list li").count() == 30
    p.fill("#find", "")
    assert p.inner_text("#count") == "Showing 10 of 992 matches"
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(width, "paper retrieval, gains, losses and title search passed")


def check_layout(p, width):
    """Check all three layouts, the separate camp test and a private file round trip."""
    import layout

    path = (layout.HERE / "index.html").resolve().as_uri()
    p.goto(path)
    p.wait_for_selector("#viewer")
    assert p.inner_text("#space-common") == "13 → 24"
    assert p.input_value("#pick") == "name-02-1-0-yn"
    assert p.locator("#answers tbody tr td:first-of-type").all_text_contents()[:2] == [
        "yes",
        "no",
    ]
    p.select_option("#view", "original-lost")
    assert p.locator("#pick option").count() == 8
    p.click("#next")
    url = p.url
    p.reload()
    p.wait_for_selector("#viewer")
    assert url == p.url
    p.select_option("#host", "cpu")
    assert p.inner_text("#space-common") == "14 → 24"
    p.select_option("#test", "camp")
    assert "16/32" in p.inner_text("#finding")
    p.click("#document-local")
    assert "18 cut off" in p.inner_text("#finding")
    p.select_option("#view", "controls")
    assert p.locator("#pick option").count() == 16
    p.click("#jump")
    with p.expect_download() as save:
        p.click("#save")
    assert save.value.suggested_filename == "layout.json"
    assert save.value.path().read_bytes() == (layout.HERE / "example.json").read_bytes()
    answers = layout.HERE / "example-results.json"
    p.set_input_files("#file", answers)
    p.wait_for_selector("#mine tbody tr")
    assert "position 37" in p.inner_text("#message")
    assert "restored every reply" in p.inner_text("#message")
    assert p.locator("#mine tbody tr").count() == 3
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    p.fill("#question", "Which answer?")
    assert p.locator("#mine").is_hidden()
    p.set_input_files("#file", answers)
    p.wait_for_function(
        "document.getElementById('message').textContent.includes('current text')"
    )
    assert p.locator("#mine").is_hidden()
    p.fill("#before", "One ")
    p.click("#save")
    assert "whitespace" in p.inner_text("#message")
    print(width, "layout swaps and local file check passed")


def check_cross(p, width):
    """Change one part at a time and replay the private four-prompt export."""
    import cross
    import scope_check

    path = (cross.HERE / "index.html").resolve().as_uri()
    p.goto(path)
    p.wait_for_selector("#viewer")
    assert p.inner_text("#document-common") == "5 → 3"
    assert p.inner_text("#lines-common") == "19 → 24"
    assert "fixed 17" in p.inner_text("#finding") and "broke 17" in p.inner_text(
        "#finding"
    )
    assert p.input_value("#pick") == "name-01-0-0-ny"
    p.click("#jump")
    assert p.locator("#try").evaluate("el=>el.open")
    assert not p.is_checked("#edit")
    with p.expect_download() as save:
        p.click("#save")
    assert all(not r["edit"] for r in scope_check.requests(save.value.path()))
    p.check("#edit")
    with p.expect_download() as save:
        p.click("#save")
    assert save.value.suggested_filename == "four.jsonl"
    assert save.value.path().read_bytes() == (cross.HERE / "example.jsonl").read_bytes()
    answers = cross.HERE / "example-results.jsonl"
    p.set_input_files("#file", answers)
    p.wait_for_selector("#mine tbody tr")
    assert p.locator("#mine tbody tr").count() == 4
    assert "cut off" in p.inner_text("#mine")
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    p.fill("#askB", "Changed question?")
    assert not p.is_visible("#mine")
    p.set_input_files("#file", answers)
    expect(p.locator("#message")).to_have_text(re.compile("^Cannot"))
    assert not p.is_visible("#mine")
    p.click("#use")
    p.click("#try summary")
    p.select_option("#view", "lost")
    assert p.input_value("#pick") == "name-01-1-0-ny"
    assert p.locator("#answers tbody tr").nth(1).locator("td").all_inner_texts()[
        :2
    ] == ['"yes"', "wrong"]
    p.click("#variants summary")
    p.wait_for_selector("#family tr[aria-current]")
    assert p.locator("#family tbody tr").count() == 8
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    p.click("#lines-common")
    assert p.input_value("#pick") == "name-01-1-0-ny"
    assert p.text_content("#prompt").startswith("Two people each use two names.")
    p.select_option("#host", "cpu")
    p.click("#headed-local")
    p.reload()
    p.wait_for_selector("#viewer")
    assert (
        p.input_value("#host") == "cpu" and p.input_value("#pick") == "name-01-1-0-ny"
    )
    assert p.text_content("#prompt").startswith("Summer camp album notes\n")
    assert "From the album notes" in p.text_content("#prompt")
    p.select_option("#view", "controls")
    assert p.is_disabled("#use") and not p.is_visible("#variants")
    assert "Unselected" in p.inner_text("#answers")
    p.click("#next")
    p.click("#back")
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(
        width,
        "document swaps, both wordings, private export and stale result rejection passed",
    )


def check_scope(p, width):
    """Trace one lost control, replay the matched names and save a local batch."""
    import scope
    import scope_check
    import scope_reference

    uri = (scope.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#host=gpu&view=spill&id=sum-09")
    p.wait_for_selector("#viewer")
    assert p.inner_text("#link") == "sum-09"
    assert "119 plus 20" in p.inner_text("#prompt")
    assert p.locator("#replies tbody tr").nth(3).locator("td").all_inner_texts() == [
        '"yes"',
        "wrong",
        "9693 151645",
    ]
    p.click("#back")
    assert p.inner_text("#link") == "mention-22"
    p.click("#next")
    assert p.inner_text("#link") == "sum-09"
    assert not p.is_visible("#versions")
    p.goto(uri + "#host=gpu&view=fixed&id=name-24-1-1-ny")
    p.click("#versions summary")
    p.wait_for_selector("#family tbody tr[aria-current]")
    assert p.locator("#family tbody tr").count() == 8
    assert (
        p.locator("#family tbody tr td:last-child").all_inner_texts() == ["right"] * 8
    )
    assert (
        p.locator("#family tbody tr td:nth-child(3)").all_inner_texts() == ["right"] * 8
    )
    assert p.locator("#family [aria-current] a").inner_text() == "Both · no first"
    p.locator("#family a").first.click()
    assert p.inner_text("#link") == "name-24-0-0-ny"
    assert p.input_value("#view") == "all"
    p.select_option("#view", "fixed")
    item = p.inner_text("#link")
    p.select_option("#format", "old")
    expected = next(
        r["prompt"]
        for g in scope_reference.groups().values()
        for r in g
        if r["id"] == item
    )
    assert p.text_content("#prompt") == expected
    assert p.locator("#replies tbody tr").count() == 3
    p.reload()
    p.wait_for_selector("#viewer")
    assert p.input_value("#format") == "old" and p.inner_text("#link") == item
    p.select_option("#host", "cpu")
    p.select_option("#view", "doc0")
    p.select_option("#format", "simple")
    p.click("#method summary")
    assert p.locator("#formats tbody tr").count() == 6
    assert p.locator("#formats tbody tr").last.locator("td").all_inner_texts() == [
        "0",
        "1",
        "1",
    ]
    p.click("#try summary")
    p.click("#add")
    p.locator("#requests textarea").nth(1).fill("Who said “yes”?\nCheck the document.")
    p.locator("#requests button").nth(2).click()
    with p.expect_download() as save:
        p.click("#save")
    assert save.value.suggested_filename == "requests.jsonl"
    rows = list(scope_check.requests(save.value.path()))
    assert [r["edit"] for r in rows] == [True, False, False]
    assert rows[-1]["prompt"] == p.text_content("#prompt")
    assert rows[1]["prompt"] == "Who said “yes”?\nCheck the document."
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(width, "request selection, matched formats and local batch export passed")


def check_switch(p, width):
    """Trace a lost answer, its strongest competitor and the independent follow-up."""
    import switch
    import switch_report
    from research.switch.lift import verify as second

    page = (switch.HERE / "index.html").resolve().as_uri()
    p.goto(page + "#host=gpu&view=case&id=switch-01-0-0-1-ny")
    p.wait_for_selector("#viewer")
    assert p.inner_text("#link") == "switch-01-0-0-1-ny"
    assert p.inner_text("#prompt") == switch.groups()["person-0-0-1-ny"][0][0]
    assert p.locator("#answers tbody tr").nth(3).locator("td").all_inner_texts() == [
        '"Yes"',
        "wrong",
        "9454 151645",
    ]
    p.locator("#numbers summary").click()
    assert "“Yes”" in p.inner_text("#other")
    assert p.locator("#logits tbody tr").nth(1).locator("td").all_inner_texts() == [
        "39.5",
        "33.25",
        "6.25",
    ]
    p.click("#swap")
    assert p.inner_text("#summary") == "Expected no"
    p.click("#reverse")
    p.click("#order")
    assert p.inner_text("#prompt") == switch.groups()["person-0-1-0-yn"][0][0]
    p.click("#followup > summary")
    p.click("#lostChecks summary")
    scores = switch_report.report()
    lift = second.report()
    for host in ("cpu", "gpu"):
        p.select_option("#host", host)
        s = scores[host]
        assert p.locator("#scores tbody tr td:first-of-type").all_inner_texts() == [
            str(len(s["scores"][arm]["complete"])) for arm in switch.ARMS
        ]
        assert p.locator("#lostList p").count() == len(
            lift[host]["changes"]["lift"]["checks"]["lost"]
        )
        assert "70 plus 7" in p.inner_text("#lostList")
        for arm in ("edit", "line", "random"):
            changes = s["changes"][arm]
            for k, sub in (("lost", "broken"), ("gained", "fixed")):
                if not changes[k]:
                    continue
                p.locator(
                    f'#scores button[aria-label^="{arm.capitalize()} {k}"]'
                ).click()
                first = p.inner_text("#link")
                assert first in changes[sub]
                p.click("#next")
                p.click("#back")
                assert p.inner_text("#link") == first
        p.select_option("#view", "controls")
        assert p.locator("#variants").is_hidden()
        assert p.locator("#answers tbody tr").count() == 4
        p.select_option("#view", "other")
        assert p.inner_text("#link") not in s["scores"]["edit"]["folded"]["recovered"]
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    saved = p.inner_text("#link")
    p.reload()
    p.wait_for_selector("#viewer")
    assert p.inner_text("#link") == saved
    p.goto(page + "#host=no&view=toString&id=__proto__")
    assert p.inner_text("#link").startswith("switch-")
    print(width, "readout edit, controls, first token and follow-up")


def check_pairs(p, width, uri=None):
    """Match the displayed records to the registered short prompts and exports."""
    import pairs
    import pairs_check
    import pairs_report

    page = uri or (pairs.HERE / "index.html").resolve().as_uri()
    p.goto(page)
    p.wait_for_selector("#viewer")
    assert p.inner_text("#first td:first-of-type") == "Diego and Felix"
    assert p.inner_text("#line td:first-of-type") == "yes (wrong)"
    assert p.locator("#scores tbody tr:first-child td").all_inner_texts() == [
        "66/96",
        "86/96",
    ]
    p.uncheck("#reverse")
    assert p.inner_text("#line td:first-of-type") == "no (right)"
    p.check("#reverse")
    p.click("#line button:first-of-type")
    assert p.inner_text("#prompt") == pairs.groups()["line-1-0-1-ny"][0][0]
    assert "Token IDs" in p.inner_text("#reply")
    assert "--question pairs-01-1" in p.text_content("#command")
    with p.expect_download() as job:
        p.click("#one")
    assert job.value.path().read_bytes() == pairs_check.cli.export(
        pairs_report.Sample(question="pairs-01-1").items()
    )
    p.click("#gained")
    assert "7/8" in p.inner_text("#finding") and p.input_value("#q") == "3"
    p.click("#lost")
    assert p.input_value("#n") == "6" and "Miguel" in p.inner_text("#question")
    saved = p.url
    p.select_option("#host", "smol")
    assert p.is_disabled("#gained") and p.is_disabled("#lost")
    p.click("#stuck")
    assert p.locator("#person button").all_inner_texts() == ["no", "no"]
    p.click("#try > summary")
    fields = p.locator("#personal input")
    fields.first.fill("<script>")
    assert not p.locator("#manual input").count()
    fields.first.fill("Iris")
    for j, value in enumerate(["yes", "yes", "no", "no"]):
        p.locator("#manual input").nth(j).fill(value)
    assert "4/4 correct" in p.inner_text("#verdict")
    p.select_option("#word", "line")
    assert p.locator("#manual input").first.input_value() == ""
    group = pairs.groups([["Iris", "Sam", "Jo", "Kim"]])
    assert p.locator("#manual pre").all_inner_texts() == [
        v[0][0]
        for k, v in group.items()
        if k.startswith("line-0-") and k.endswith("yn")
    ]
    assert "Iris" not in p.url
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with p.expect_download() as job:
        p.click("#save")
    assert job.value.path().read_bytes() == pairs_check.cli.export(pairs_report.items())
    p.goto("about:blank")
    p.goto(saved)
    assert p.is_visible("#reply") and "Miguel" in p.inner_text("#question")
    assert p.input_value("#host") == "gpu"
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(
        width,
        "partner swaps, harmless edits, private checks, 16 and 1536 exports passed",
    )


def check_locate(p, width, uri=None):
    """Trace fixes, losses, right answers with a wrong source and key-free exports."""
    import locate
    import locate_check
    import locate_report

    page = uri or (locate.HERE / "index.html").resolve().as_uri()
    p.goto(page)
    p.wait_for_selector("#viewer")
    assert "turned a right answer into an error" in p.inner_text("#finding")
    assert "fixed 17 answers and broke 17" in p.inner_text("#effects")
    assert p.locator("#scores tbody tr:last-child td").all_inner_texts() == [
        "192/192",
        "24/24",
        "48",
    ]
    assert p.locator("#scores td").evaluate_all(
        "cells=>cells.every(c=>{const r=document.createRange();r.selectNodeContents(c);return r.getClientRects().length===1})"
    )
    p.click("#answers button:text-is('Repeat row')")
    assert p.inner_text("#prompt") == locate.groups()["target-0-another-ny"][0][0]
    assert "Token IDs" in p.inner_text("#reply")
    p.click("#fixed")
    assert "fixed the answer" in p.inner_text("#finding")
    p.click("#broken")
    assert "turned a right answer" in p.inner_text("#finding")
    p.select_option("#host", "smol")
    p.select_option("#n", "11")
    p.select_option("#slot", "0")
    assert p.locator("#answers tbody tr:first-child td").all_inner_texts() == [
        "3. Emily",
        "Perry",
        "Invalid",
    ]
    assert "stop here" in p.inner_text("#derived")
    p.click("#miss")
    assert p.input_value(
        "#n"
    ) == "22" and "right answer from the wrong row" in p.inner_text("#derived")
    p.select_option("#word", "this")
    p.select_option("#order", "yn")
    p.click("#answers button:text-is('Copy row 1')")
    assert "Polly" in p.inner_text("#reply")
    saved = p.url
    p.click("#try > summary")
    p.fill("#OWNER", "<script>")
    assert not p.locator("#manual input").count()
    p.fill("#OWNER", "Anya")
    for j, value in enumerate(["Anya", "yes", "no"]):
        p.locator("#manual input").nth(j).fill(value)
    assert p.inner_text("#verdict") == "Copy right. Comparison right. Verdict wrong."
    p.check("#swap")
    assert p.locator("#manual input").first.input_value() == ""
    private = dict(locate.prompts(locate.case(["Anya", "Ann", "Jess", "Kim"]), 0))
    assert p.locator("#manual pre").all_inner_texts() == [
        private[k][0] for k in ("copy-1", "same-1-yn", "direct-1-this-yn")
    ]
    assert "Anya" not in p.url
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with p.expect_download() as job:
        p.click("#download")
    assert job.value.path().read_bytes() == locate_check.cli.export(
        locate_report.items()
    )
    p.goto("about:blank")
    p.goto(saved)
    assert p.is_visible("#reply") and "Polly" in p.inner_text("#reply")
    assert p.input_value("#OWNER") == "Anna"
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(
        width,
        "row lookup, losses, wrong evidence, private prompts and 768 exports passed",
    )


def check_letters(p, width, uri=None):
    """Check all six formats, links, private input handling and the offline export."""
    import letter_check
    import letter_report
    import letters

    page = uri or (letters.HERE / "index.html").resolve().as_uri()
    p.goto(page + "#host=gpu&n=1&q=another1&source=1&probe=b-yn")
    p.wait_for_selector("#viewer")
    assert "Jennifer" in p.inner_text("#question")
    assert p.inner_text("#prompt") == letters.groups()["another1-b-yn"][0][0]
    assert p.locator("#answers tbody tr td:first-of-type").all_inner_texts() == [
        "B → no",
        "B → yes",
        "no",
    ]
    assert "yes first" in p.inner_text("#finding") and "Token IDs" in p.inner_text(
        "#reply"
    )
    p.click("#owner")
    assert p.inner_text("#question") == letters.questions()["another2"][0][0]
    assert p.inner_text("#key").endswith("yes")
    p.click("#inverse")
    assert p.inner_text("#key").endswith("no") and "this person" in p.inner_text(
        "#question"
    )
    for d in ("try", "pairs", "method", "export"):
        p.click("#" + d + " summary")
    assert "576 of 576" in p.inner_text("#recovery")
    for host in ("gpu", "smol") if uri else ("gpu", "cpu", "smol"):
        p.select_option("#host", host)
        for arm in ("original", "project", "restored"):
            p.select_option("#arm", arm)
            for k in ("mapping", "order", "gain", "loss", "invalid", "all"):
                p.select_option("#filter", k)
                if p.is_enabled("#next"):
                    p.click("#next")
                    assert p.evaluate("k=>inspect(here()).filters[k]", k)
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#arm", "project")
    assert "192 of 192" in p.inner_text("#summary")
    p.select_option("#mode", "folded")
    assert p.is_visible("#note")
    assert p.is_disabled("#copy")
    p.fill("#custom", "Is 9 larger than 12?")
    p.evaluate(
        "Object.defineProperty(navigator,'clipboard',{value:{writeText:async t=>{window.copiedText=t}},configurable:true})"
    )
    p.click("#copy")
    assert p.evaluate("window.copiedText") == p.inner_text("#manual")
    p.evaluate("delete navigator.clipboard")
    for f, items in letter_check.personal("Is 9 larger than 12?").items():
        k = f[4:]
        p.select_option("#format", k)
        assert p.inner_text("#manual") == items[0][0]
        p.fill("#own-" + k, "no" if "plain" in k else "B")
    assert "meaning changed" in p.inner_text("#observed")
    p.fill("#own-b-yn", "A")
    p.fill("#own-b-ny", "A")
    assert "All six mean no" in p.inner_text("#observed")
    p.fill("#own-plain-yn", "yes")
    p.fill("#own-plain-ny", "yes")
    assert "disagrees" in p.inner_text("#observed") and "All six" not in p.inner_text(
        "#observed"
    )
    p.fill("#own-a-yn", "B.")
    assert "Invalid" in p.inner_text("#observed")
    p.fill("#custom", "</script><img src=x>")
    assert p.locator("img").count() == 0 and p.input_value("#own-a-yn") == ""
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with p.expect_download() as job:
        p.click("#save")
    assert job.value.path().read_bytes() == letter_check.cli.export(
        letter_report.items()
    )
    url = p.locator("#link").evaluate("a=>a.href")
    assert "img" not in url and "custom" not in url
    expected = [
        p.inner_text("#" + id)
        for id in ("question", "answers", "prompt", "reply", "scores", "summary")
    ]
    p.goto("about:blank")
    p.goto(url)
    assert expected == [
        p.inner_text("#" + id)
        for id in ("question", "answers", "prompt", "reply", "scores", "summary")
    ]
    print(
        width,
        "letter mapping, order changes, private questions, reply decoding and 864 exports passed",
    )


def check_order(p, width, uri=None):
    """Test the study, article links, filters and key-free download."""
    import order_check
    import order_report
    import order_study

    page = uri or (order_study.HERE / "index.html").resolve().as_uri()
    p.goto(
        page
        + "#n=14&host=gpu&task=rows&side=listed&state=missing&row=2&source=1&arm=project&probe=3&breakdown=1"
    )
    p.wait_for_selector("#viewer")
    assert "Erik" in p.inner_text("#question") and "Jessica" in p.inner_text("#two")
    assert "got 2 of 4" in p.inner_text("#why") and "got 0 right" in p.inner_text(
        "#why"
    )
    assert (
        p.inner_text("#prompt") == order_study.evaluation()["another2ny-listed-1"][13]
    )
    assert "Token IDs" in p.inner_text("#reply")
    assert "Rejected" in p.inner_text("#verdict")
    p.click("#name")
    assert "Victoria" in p.inner_text("#question")
    p.click("#row")
    p.click("#change")
    assert "Erik" in p.inner_text("#one")
    for section in ["method", "decision", "export"]:
        p.click("#" + section + " summary")
    assert "840 of 840" in p.inner_text("#recovery")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for host in ["gpu", "smol"] if uri else ["gpu", "cpu", "smol"]:
        p.select_option("#host", host)
        for task in ("rows", "sum", "copy"):
            p.select_option("#task", task)
            for key in (
                "all",
                "perfect",
                "wrong",
                "gain",
                "loss",
                "stableWrong",
                *(["flip", "toRight", "toWrong"] if task == "rows" else []),
            ):
                p.select_option("#filter", key)
                if p.is_enabled("#next"):
                    p.click("#next")
                    assert p.evaluate("k=>here().filters[k]", key)
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#filter", "loss")
    assert "6 of 24" in p.inner_text("#count")
    p.click("#next")
    assert "got 1 of 1" in p.inner_text("#why") and "got 0 right" in p.inner_text(
        "#why"
    )
    p.select_option("#task", "rows")
    p.click("#case summary")
    for spelling in ("title", "lower"):
        p.select_option("#form", spelling)
        p.select_option("#caseProbe", "3")
        p.select_option("#ruleMode", "folded" if spelling == "title" else "strict")
        assert ("No or Yes" if spelling == "title" else "no or yes") in p.inner_text(
            "#casePrompt"
        )
        assert "Token IDs" in p.inner_text("#caseReply")
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with p.expect_download() as job:
        p.click("#save")
    assert job.value.path().read_bytes() == order_check.cli.export(order_report.items())
    url = p.locator("#link").evaluate("(a)=>a.href")
    expected = [
        p.inner_text("#" + id)
        for id in ("question", "casePrompt", "reply", "answers", "scores", "caseReply")
    ]
    p.goto("about:blank")
    p.goto(url)
    assert expected == [
        p.inner_text("#" + id)
        for id in ("question", "casePrompt", "reply", "answers", "scores", "caseReply")
    ]
    p.goto(page + "?sum=1#n=1&host=smol&task=sum&case=1")
    assert p.locator("#exact tbody tr td:first-of-type").all_inner_texts() == [
        '"NO"',
        '"No"',
        '"yes"',
    ]
    p.click("#jump")
    assert p.input_value("#task") == "rows"
    assert p.evaluate("state==='missing' && row===1 && side==='alias'")
    print(
        width,
        "order projection, token recovery, spelling controls, filters and 840 exports passed",
    )


def check_reversal(p, width):
    """Check all four chats, both laptop controls, the blind quiz and both exports."""
    import explicit_owner
    import reversal
    import reversal_check
    import someone

    uri = (reversal.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&host=gpu&mode=single&row=2&side=alias&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results") and "Miles" in p.inner_text("#question")
    p.click('#quiz button:text-is("NO")')
    assert "Correct." in p.inner_text("#why") and "second word" in p.inner_text(
        "#pattern"
    )
    p.click("#row")
    assert p.is_visible("#quiz")
    p.uncheck("#blind")
    assert "All four answers match" in p.inner_text("#pattern")
    p.click("#change")
    assert "someone else" in p.inner_text("#why")
    p.click("#name")
    for section in ("screen", "control", "source", "breakdown", "export"):
        p.click("#" + section + " summary")
    assert p.locator("#byOrder tbody tr").last.locator("td").all_inner_texts() == [
        "118",
        "7",
        "144",
    ]
    assert "YES first won 24, NO first won 0" in p.inner_text("#byTopic")
    p.select_option("#topic", "3")
    for n, key in enumerate(("this1yn", "another1yn", "this1ny", "another1ny")):
        p.select_option("#probe", str(n))
        assert p.input_value("#prompt") == reversal.groups()[key + "-listed-2"][2][0]
        assert "Token IDs" in p.inner_text("#reply")
    for variant, study in (("someone", someone), ("explicit", explicit_owner)):
        p.select_option("#word", variant)
        for option, order in (("1", "yn"), ("3", "ny")):
            p.select_option("#extra", option)
            assert (
                p.inner_text("#extraPrompt")
                == study.groups()["another1" + order + "-listed-2"][2][0]
            )
            assert "Token IDs" in p.inner_text("#extraReply")
    for n, w in enumerate(("YES", "NO", "YES", "NO")):
        p.fill("#input" + str(n), w)
    p.click("#check")
    assert "All four are wrong" in p.inner_text("#feedback")
    p.fill("#input0", "YES.")
    p.click("#check")
    assert "Enter YES or NO" in p.inner_text("#feedback")
    for button, n in [("saveTopic", 3), ("save", None)]:
        with p.expect_download() as job:
            p.click("#" + button)
        assert job.value.path().read_bytes() == reversal_check.cli.export(
            reversal_check.examples(n)
        )
    for host in ("cpu", "gpu", "small"):
        p.select_option("#host", host)
        assert p.is_visible("#control") == (host == "gpu")
        for mode in ("batch", "single"):
            p.select_option("#mode", mode)
            for order in ("ny", "yn"):
                p.select_option("#order", order)
                assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            for key in [
                "yes",
                "no",
                "wrong",
                "correct",
                "first",
                "second",
                "mixed",
                "invalid",
                "flip",
                "layout",
            ]:
                p.select_option("#filter", key)
                if p.is_enabled("#next"):
                    p.click("#next")
                    assert p.evaluate(
                        "key=>result(topic(),side,state,row).filters[key]", key
                    )
    assert "host=small" in p.get_attribute("#link", "href")
    print(
        width, "inverse questions, option swaps, both controls and 768 exports passed"
    )


def check_owners(p, width):
    """Match both prompt variants to Python and test the saved answer explorer."""
    import owner_check
    import owners
    import visible

    uri = (owners.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&host=gpu&mode=single&side=alias&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results") and "delivers" not in p.inner_text("body")
    p.click('#quiz button:text-is("1")')
    assert "Correct." in p.inner_text("#why") and "Conflict" in p.inner_text("#choices")
    p.click("#name")
    assert p.is_visible("#quiz")
    p.uncheck("#blind")
    p.select_option("#topic", "8")
    assert "Erin" in p.inner_text("#untouched")
    before = p.inner_text("#choices")
    p.click("#change")
    assert "Neither name" in p.inner_text("#why") and p.inner_text("#choices") != before
    for el in ["claims", "source", "breakdown", "control", "export"]:
        p.click("#" + el + " summary")
    for probe in (*owners.PROBES, "alone1", "alone2"):
        p.select_option("#probe", probe)
        q = probe.replace("alone", "check") + "-listed-1"
        grid = visible.groups() if probe.startswith("alone") else owners.groups()
        assert p.input_value("#question") == grid[q][7][0]
        assert "Token IDs" in p.inner_text("#reply")
    p.fill("#mine1", "YES")
    p.fill("#mine2", "YES")
    p.click("#check")
    assert "Conflict" in p.inner_text("#feedback")
    p.fill("#mine1", "NO")
    p.fill("#mine2", "NO")
    p.click("#check")
    assert "NONE agrees" in p.inner_text("#feedback")
    for button, n in [("saveTopic", 8), ("save", None)]:
        with p.expect_download() as job:
            p.click("#" + button)
        assert job.value.path().read_bytes() == owner_check.cli.export(
            owner_check.examples(n)
        )
    for host in ("cpu", "gpu", "small"):
        p.select_option("#host", host)
        assert p.is_visible("#control") == (host == "gpu")
        for mode in ("batch", "single"):
            p.select_option("#mode", mode)
            for key in [
                "conflict",
                "flip",
                "invalid",
                "fixed",
                "lost",
                "layout",
                "invented",
            ]:
                p.select_option("#filter", key)
                if p.is_enabled("#next"):
                    p.click("#next")
                    assert p.evaluate(
                        "key=>result(topic(),side,state).filters[key]", key
                    )
                assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert "host=small" in p.get_attribute("#link", "href")
    print(width, "row checks, laptop control, browser scoring and 480 exports passed")


def check_rows(p, width):
    """Check that the offline reader and the command line send identical prompts."""
    import absence
    import brief_rows
    import row_check
    import rows

    uri = (rows.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&host=gpu&mode=batch&side=alias&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results") and "morning" not in p.inner_text("body")
    assert "Fred" in p.inner_text("#person")
    p.click('#quiz button:text-is("1")')
    p.wait_for_selector("#results")
    assert "Row 1 belongs to Olivia" in p.inner_text("#why")
    assert "morning" in p.inner_text("#answers")
    p.click("#name")
    assert p.is_visible("#quiz")
    p.uncheck("#blind")
    p.click("#change")
    assert "Neither name" in p.inner_text("#why")
    for el in ["source", "brief", "try", "across", "breakdown", "export"]:
        p.click("#" + el + " summary")
    p.click("#brief details summary")
    for word in ("NO", "UNKNOWN", "NONE"):
        p.select_option("#word", word)
        shown = p.inner_text("#wordPrompt").split("\n\nLaptop")[0]
        if word == "NONE":
            expected = brief_rows.groups()["index-listed-2"][0][0]
        else:
            expected = absence.groups()[word.lower() + "-listed-2"][0][0]
        assert shown == expected
    for k in brief_rows.PROBES:
        p.select_option("#extra", k)
        shown = p.inner_text("#extraText").split("\n\nLaptop")[0]
        assert shown == brief_rows.groups()[k + "-listed-2"][0][0]
    p.select_option("#topic", "21")
    assert p.locator("#machines tbody tr").count() == 6
    for probe in rows.PROBES:
        p.select_option("#probe", probe)
        assert p.input_value("#question") == rows.groups()[probe + "-listed-2"][20][0]
        assert "Token IDs" in p.inner_text("#reply")
    p.click("#check")
    assert "Enter 1" in p.inner_text("#feedback")
    for el, txt in [("mine", "1"), ("mineA", "NONE"), ("mineB", "2")]:
        p.fill("#" + el, txt)
    p.click("#check")
    assert "1 of 3" in p.inner_text("#feedback")
    for selector, topic in (("#saveTopic", 21), ("#save", None)):
        with p.expect_download() as job:
            p.click(selector)
        out = job.value.path().read_bytes()
        assert out == row_check.cli.export(row_check.examples(topic))
    for host in ("cpu", "gpu", "small"):
        p.select_option("#host", host)
        for layout in ("batch", "single"):
            p.select_option("#mode", layout)
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            for key in ["fixed", "invented", "switched", "conflict", "layout", "lost"]:
                p.select_option("#filter", key)
                if p.is_enabled("#next"):
                    p.click("#next")
                    assert p.evaluate(
                        "result(topic(),side,state).filters[" + json.dumps(key) + "]"
                    )
    assert not p.input_value("#mine")
    assert "host=small" in p.get_attribute("#link", "href")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(width, "source choices, 672 exports and both laptop controls passed")


def check_steps(p, width):
    """Check all prompt formats, key substitutions and the separate laptop comparison."""
    import step_check
    import steps

    uri = (steps.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&host=cpu&mode=batch&side=alias&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results")
    assert "Helen and Brian" in p.inner_text("#record")
    assert "Brian ships a small box." in p.inner_text("#claim")
    p.click("#try summary")
    g = steps.groups()
    for i, probe in enumerate(steps.PROBES):
        p.select_option("#probe", index=i)
        assert p.input_value("#question") == g["cannot-alias-2-" + probe][0][0]
    p.click("#word")
    assert p.input_value("#question") == g["can-alias-2-entry"][0][0]
    p.click("#quiz button:has-text('UNKNOWN')")
    assert "You chose UNKNOWN. The key is UNKNOWN" in p.inner_text("#why")
    p.click("#name")
    assert p.is_visible("#quiz")
    p.uncheck("#blind")
    p.click("#word")
    assert "Helen ships" in p.inner_text("#claim")
    p.select_option("#state", "missing")
    assert "Neither name" in p.inner_text("#why")
    p.click("#fix summary")
    p.check("#fixRule")
    p.check("#fixEntry")
    assert "→ UNKNOWN" in p.inner_text("#preview")
    p.select_option("#state", "match")
    assert not p.is_checked("#fixEntry")
    p.click("#follow summary")
    assert p.locator("#lookup tbody tr").count() == 3
    p.click("#compare summary")
    p.select_option("#variant", "swap")
    assert "Helen ships a large box." in p.input_value("#lookupPrompt")
    p.fill("#before", "A")
    p.fill("#after", "B")
    p.fill("#bare", "A")
    p.click("#check")
    assert "2 of 3 correct" in p.inner_text("#report")
    p.click("#word")
    assert p.input_value("#before") == ""
    p.click("#compare summary")
    p.click("#across summary")
    assert p.locator("#machines tbody tr").count() == 7
    p.click("#raw summary")
    p.click("#errors summary")
    for choice, expected in [
        ("losses", "lost a correct"),
        ("gains", "fixed the answer"),
        ("both", "Both parts are right"),
    ]:
        p.select_option("#filter", choice)
        p.click("#next")
        assert expected in p.inner_text("#outcome")
    p.select_option("#filter", "layout")
    p.click("#next")
    batch = p.inner_text("#text")
    assert "steps-" in batch and "Token IDs" in batch
    p.select_option("#mode", "single")
    assert p.inner_text("#text") != batch
    for host in ("small", "cpu", "gpu"):
        p.select_option("#host", host)
        for layout in ("batch", "single"):
            p.select_option("#mode", layout)
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#topic", "14")
    assert "n=14" in p.get_attribute("#link", "href")
    p.click("#export summary")
    for selector, topic in (("#saveTopic", 14), ("#save", None)):
        with p.expect_download() as job:
            p.click(selector)
        rows = [json.loads(line) for line in job.value.path().read_bytes().splitlines()]
        assert rows == [
            {k: x[k] for k in ("id", "system", "prompt")}
            for x in step_check.examples(topic)
        ]
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(
        width,
        "entry verdicts, substitutions, laptop controls and all 864 exports passed",
    )


def check_rules(p, width):
    """Check that the only text change in the two explicit prompts is cannot vs can."""
    import rule_check
    import rules

    uri = (rules.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&host=cpu&mode=batch&side=alias&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results")
    assert "Kelly and Simon" in p.inner_text("#record")
    assert "Simon raises a red flag." in p.inner_text("#claim")
    p.click("#try summary")
    first = p.input_value("#question")
    assert first == rules.groups()["cannot-alias-2"][0][0]
    p.click("#reveal")
    assert "both verdicts" in p.inner_text("#message")
    p.fill("#a", "NO")
    p.click("#word")
    assert p.input_value("#question") == first.replace("cannot", "can")
    assert p.input_value("#a") == "NO"
    p.fill("#b", "UNKNOWN")
    p.click("#reveal")
    assert "Both right. UNKNOWN" in p.inner_text("#why")
    p.click("#name")
    assert "Kelly raises a red flag." in p.inner_text("#claim")
    assert p.is_visible("#quiz") and not p.input_value("#a")
    p.uncheck("#blind")
    p.click("#word")
    assert "NO." in p.inner_text("#why")
    p.select_option("#state", "missing")
    assert "Neither name" in p.inner_text("#why")
    p.select_option("#state", "match")
    assert p.locator("#answers tbody tr").last.locator("td").all_inner_texts() == [
        "YES",
        "YES",
    ]
    p.select_option("#filter", "losses")
    p.click("#next")
    assert "lost a correct pair" in p.inner_text("#outcome")
    p.click("#across summary")
    p.click("#raw summary")
    assert p.locator("#machines tbody tr").count() == 6
    assert "Token IDs" in p.inner_text("#text")
    p.select_option("#filter", "layout")
    p.click("#next")
    batch = p.inner_text("#text")
    assert "rules-" in batch
    p.select_option("#mode", "single")
    assert batch != p.inner_text("#text")
    p.click("#lookup summary")
    assert "240 of 288" in p.inner_text("#baseline")
    for h in ("small", "cpu", "gpu"):
        p.select_option("#host", h)
        for mode in ("batch", "single"):
            p.select_option("#mode", mode)
            assert p.locator("#summary tbody tr").count() == 3
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#topic", "14")
    assert "n=14" in p.get_attribute("#link", "href")
    p.click("#export summary")
    for selector, topic in (("#saveTopic", 14), ("#save", None)):
        with p.expect_download() as job:
            p.click(selector)
        rows = [json.loads(line) for line in job.value.path().read_bytes().splitlines()]
        assert rows == [
            {k: x[k] for k in ("id", "system", "prompt")}
            for x in rule_check.examples(topic)
        ]
    p.fill("#first", p.input_value("#second"))
    p.click("#case")
    assert "different" in p.inner_text("#error")
    p.fill("#first", "plays for the red team.")
    with p.expect_download() as job:
        p.click("#case")
    assert rule_check.personal(job.value.path()) == [
        "team membership",
        "plays for the red team.",
        "plays for the blue team.",
    ]
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(
        width, "rule pairs, blind verdicts, reference, cases and all 576 exports passed"
    )


def check_resolve(p, width):
    """Check blind scoring, gains, wrong identities, the new guess and both exports."""
    import resolve
    import resolve_check

    uri = (resolve.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#host=cpu&mode=batch&n=1&side=right&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results")
    assert "Anna and Joy" in p.inner_text("#facts")
    claim = p.inner_text("#claim")
    p.click("#reveal")
    assert "Choose both" in p.inner_text("#message")
    p.select_option("#name", "Anna")
    p.select_option("#verdict", "NO")
    p.click("#reveal")
    assert "You got both right" in p.inner_text("#why") and "fixed" in p.inner_text(
        "#why"
    )
    p.click("#switch")
    assert "Tom and Joy" in p.inner_text("#facts") and claim == p.inner_text("#claim")
    assert p.is_visible("#quiz") and not p.input_value("#name")
    p.uncheck("#blind")
    p.select_option("#filter", "losses")
    p.click("#next")
    assert "lost" in p.inner_text("#why") and "Mark is the captain." in p.inner_text(
        "#claim"
    )
    assert p.input_value("#n") == "3"
    assert "side=left" in p.get_attribute("#link", "href")
    p.click("#across summary")
    assert p.locator("#layouts tbody tr").count() == 6
    p.click("#raw summary")
    assert "Token IDs" in p.inner_text("#text") and "Joy or Peter" in p.inner_text(
        "#text"
    )
    p.click("#export summary")
    for selector, topic in [("#saveTopic", 3), ("#save", None)]:
        with p.expect_download() as job:
            p.click(selector)
        rows = [json.loads(line) for line in job.value.path().read_bytes().splitlines()]
        assert rows == [
            {k: x[k] for k in ("id", "system", "prompt")}
            for x in resolve_check.examples(topic)
        ]
    p.select_option("#mode", "single")
    p.select_option("#host", "gpu")
    assert p.input_value("#mode") == "single"
    assert (
        p.locator("#summary tbody tr").nth(1).locator("td").first.inner_text() == "75"
    )
    assert p.locator("#bykey tbody tr").nth(1).locator("td").all_inner_texts() == [
        "32",
        "0",
        "12",
    ]
    assert "5 of 384" in p.inner_text("#different")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#host", "small")
    p.select_option("#filter", "wrong")
    p.click("#next")
    assert "name is wrong" in p.inner_text("#why")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(width, "identity probes, name choice, losses and 384 prompts passed")


def check_links(p, width):
    """Test both keys, the loss hidden inside a wrong pair and exports with no answers."""
    import link_check
    import links

    uri = (links.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#host=gpu&n=1&v=1&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results")
    assert p.inner_text("#facts") == "Ada uses locker 7. Ian uses locker 3."
    claim = p.inner_text("#claim")
    assert "Ray uses locker 7." in claim
    p.click("#switch")
    assert "Ray and Ian" in p.inner_text("#identity")
    assert p.inner_text("#claim") == claim
    p.click("#reveal")
    assert p.is_visible("#quiz")
    p.select_option("#a", "YES")
    p.select_option("#b", "NO")
    p.click("#reveal")
    assert "Both right" in p.inner_text("#why")
    assert p.locator("#answers tbody tr").last.locator("td").all_inner_texts() == [
        "YES",
        "NO",
    ]
    assert "side=2" in p.get_attribute("#link", "href")
    p.uncheck("#blind")
    p.select_option("#filter", "hidden")
    p.click("#jump")
    assert p.input_value("#n") == "4" and p.input_value("#v") == "3"
    assert "both versions score zero" in p.inner_text("#note")
    p.click("#across summary")
    assert p.locator("#machines tbody tr").count() == 5
    assert p.locator("#machines tbody tr").last.locator("td").all_inner_texts() == [
        "YES",
        "UNKNOWN",
    ]
    assert "Reloaded" in p.inner_text("#single")
    p.select_option("#method", "original")
    assert "method=original" in p.get_attribute("#link", "href")
    p.click("#raw summary")
    assert "Emma and Jay" in p.inner_text("#text") and "Reloaded" in p.inner_text(
        "#text"
    )
    p.click("#kinds summary")
    assert p.locator("#conditions tbody tr").count() == 6
    p.click("#checks summary")
    p.select_option("#control", "skills-24")
    assert p.is_visible("#controlText")
    p.click("#export summary")
    for selector, topic in (("#saveTopic", 4), ("#save", None)):
        with p.expect_download() as job:
            p.click(selector)
        rows = [json.loads(line) for line in job.value.path().read_bytes().splitlines()]
        assert rows == [
            {k: x[k] for k in ("id", "system", "prompt")}
            for x in link_check.examples(topic)
        ]
    for h in ("small", "cpu", "gpu"):
        p.select_option("#host", h)
        assert p.locator("#summary tbody tr").count() == 4
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#n", "24")
    p.select_option("#v", "6")
    p.click("#next")
    assert p.input_value("#n") == p.input_value("#v") == "1"
    print(
        width,
        "identity pairs, hidden loss, blind answers, controls and 288 key-free prompts passed",
    )


def check_names(p, width):
    """The same fact should settle both questions. All replies stay inspectable."""
    import name_check
    import name_reader
    import names
    import roster

    uri = (names.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#host=gpu&n=6&v=2&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results")
    assert "Sam sleeps in a house" in p.inner_text("#facts")
    assert p.inner_text("#claim") == "Sam sleeps in a tent."
    p.click('#quiz button:text-is("NO")')
    assert "Correct." in p.inner_text("#why")
    assert p.locator("#answers tbody tr").nth(2).locator("td").all_inner_texts() == [
        "NO",
        "UNKNOWN",
    ]
    p.uncheck("#blind")
    old = p.inner_text("#facts")
    p.click("#swap")
    assert (
        p.inner_text("#facts") == old
        and p.inner_text("#claim") == "Bob sleeps in a tent."
    )
    assert "who=alias" in p.get_attribute("#link", "href")
    p.click("#person")
    assert "neither name" in p.inner_text("#why")
    p.click("#exact summary")
    with p.expect_download() as save:
        p.click("#download")
    item = json.loads(save.value.path().read_bytes())
    assert item == name_reader.structured(5, 2)
    assert roster.exact(item)["answer"] == "UNKNOWN"
    p.click("#person")
    p.click("#fact")
    assert p.input_value("#v") == "1" and "matches" in p.inner_text("#why")
    p.click("#raw summary")
    assert "Reloaded" in p.inner_text("#text") and names.HINT in p.inner_text("#text")
    p.click("#both summary")
    assert "Did the correction transfer?" in p.inner_text("#results")
    assert p.locator("#conflicts tbody tr").nth(1).locator("td").all_inner_texts() == [
        "19",
        "0",
    ]
    p.click("#earlier summary")
    assert "49 of 64" in p.inner_text("#repair")
    p.click("#checks summary")
    assert "0 differences" in p.inner_text("#replay")
    p.click("#practice summary")
    p.fill("#question", "Which? <one>")
    p.fill("#key", "YES")
    p.click("#add")
    p.fill("#question", "Which? <one>")
    p.fill("#key", "NO")
    p.click("#add")
    assert "already" in p.inner_text("#notice")
    with p.expect_download() as save:
        p.click("#savePack")
    assert json.loads(save.value.path().read_bytes()) == [
        {"prompt": "Which? <one>", "expected": "YES"}
    ]
    p.click("#undo")
    assert p.is_disabled("#savePack") and "Which" not in p.url
    p.click("#export summary")
    with p.expect_download() as save:
        p.click("#save")
    assert [
        json.loads(line) for line in save.value.path().read_bytes().splitlines()
    ] == [{k: e[k] for k in ("id", "prompt", "system")} for e in name_check.examples()]
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#set", "prior")
    p.select_option("#filter", "repaired")
    p.click("#jump")
    assert "fixed that part" in p.inner_text("#note") and p.is_hidden("#exact")
    p.select_option("#set", "skills")
    assert p.is_hidden("#challenge") and p.is_hidden("#swap")
    p.select_option("#set", "numbers")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(width, "two names, hidden errors, controls and private questions passed")


def check_roster(p, width):
    """Match two instruction sets to their recorded cases and answer-free downloads."""
    import roster
    import roster_report as report

    uri = (report.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&v=1&host=gpu&mode=brief&blind=1")
    p.wait_for_selector("#quiz")
    assert (
        p.is_hidden("#results") and p.is_hidden("#personal") and p.is_hidden("#export")
    )
    fact = p.inner_text("#facts")
    assert "Amy wears a blue badge." in fact
    p.click('#quiz button:text-is("NO")')
    assert "Correct." in p.inner_text("#why")
    assert p.locator("#answers tbody tr td:last-child").all_inner_texts() == [
        "NO",
        "UNKNOWN",
        "NO",
        "NO",
    ]
    p.uncheck("#blind")
    p.click("#swap")
    assert p.inner_text("#facts") == fact.replace("Amy", "Dan")
    assert "nothing about Amy" in p.inner_text("#why")
    assert (
        p.locator("#answers tbody tr td:last-child").all_inner_texts()
        == ["UNKNOWN"] * 4
    )
    p.click("#other")
    assert p.input_value("#v") == "6" and "settles the result" in p.inner_text("#why")
    assert p.locator("#answers tbody tr td:last-child").all_inner_texts() == [
        "YES",
        "UNKNOWN",
        "YES",
        "YES",
    ]
    assert "Change Dan’s entry" in p.inner_text("#explain")
    p.click("#target")
    assert p.input_value("#v") == "8" and "Dan wears a red badge." in p.inner_text(
        "#facts"
    )
    assert p.locator("#answers tbody tr td:last-child").all_inner_texts() == ["YES"] * 4
    p.click("#manual summary")
    assert (
        p.input_value("#question")
        == report.study.question(report.study.examples()[0], 7, "direct")
        + roster.brief.SUFFIX
    )
    p.fill("#reply", "YES")
    assert p.inner_text("#grade") == "Correct."
    p.fill("#reply", "YES.")
    assert "Invalid" in p.inner_text("#grade")
    p.click("#compare summary")
    assert "43 / 174" in p.inner_text("#changes") and "189 / 0" in p.inner_text(
        "#changes"
    )
    p.click("#cost summary")
    assert "29,160" in p.inner_text("#budget")
    p.click("#pairs summary")
    assert p.locator("#judgments tbody tr").nth(1).locator("td").all_inner_texts() == [
        "0",
        "50",
        "94",
        "0",
    ]
    p.click("#personal summary")
    with p.expect_download() as save:
        p.click("#saveExample")
    assert json.loads(save.value.path().read_bytes()) == report.study.record(
        report.study.examples()[0], 7
    )
    p.fill("#entries", "Alice | red\nKate | red")
    p.fill("#first", "Alice | blue")
    p.fill("#second", "Alex | red")
    assert p.inner_text("#local") == "NO OR UNKNOWN = UNKNOWN"
    p.fill("#first", "Alice | red")
    assert p.inner_text("#local") == "YES OR UNKNOWN = YES"
    p.fill("#entries", "Weiß | red")
    p.fill("#first", "WEISS | red")
    p.click("#next")
    assert p.input_value("#entries") == "Weiß | red"
    assert p.inner_text("#local") == "YES OR UNKNOWN = YES"
    p.click("#reset")
    assert p.input_value("#entries") != "Weiß | red"
    p.fill("#entries", "Alice | red\nalice | blue")
    assert p.is_disabled("#saveExample") and "Alice" not in p.url
    p.click("#export summary")
    for mode, source in (
        ("brief", roster.brief_examples),
        ("original", report.examples),
    ):
        p.select_option("#mode", mode)
        assert p.is_disabled("#saveExample")
        with p.expect_download() as save:
            p.click("#save")
        assert [
            json.loads(line) for line in save.value.path().read_bytes().splitlines()
        ] == [{k: x[k] for k in ("id", "prompt", "system")} for x in source()]
    assert "one word only" not in p.input_value("#question") and not p.input_value(
        "#reply"
    )
    p.click("#reset")
    assert p.is_enabled("#saveExample")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.goto(uri + "#n=1&v=2&host=gpu&mode=original&alone=1&exact=1")
    p.wait_for_selector("#single")
    assert "changed" in p.inner_text("#single") and "cutoff" in p.inner_text("#raw")
    p.select_option("#mode", "brief")
    assert p.is_hidden("#alone")
    p.select_option("#filter", "masked")
    p.click("#jump")
    assert "hides a wrong part" in p.inner_text("#explain")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(
        width,
        "partial lists, one-word prompts, exact lookup and both roster exports passed",
    )


def check_everyday(p, width):
    """Check linked cases, score changes, short-circuit skips and both downloads."""
    import everyday_report as report

    uri = (report.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&v=4&form=reworded&host=gpu&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results") and p.is_hidden("#export") and p.is_hidden("#manual")
    c = report.study.examples()[1]
    note = p.inner_text("#fact")
    assert note == c["notes"][3] and p.inner_text("#left") == c["left"]
    p.click('#quiz button[value="NO YES"]')
    assert "Correct." in p.inner_text("#why")
    assert p.locator("#answers tbody td").all_inner_texts() == (
        [
            "NO",
            "YES",
            "YES",
            "—",
            "—",
            "NO",
            "—",
            "—",
            "YES",
            "NO",
            "NO",
            "NO",
            "NO",
            "YES",
            "YES",
            "NO",
            "YES",
            "YES",
        ]
    )
    assert "NO then YES" in p.inner_text("#shortcut")
    assert "144 individual calls" in p.inner_text("#saving")
    p.uncheck("#blind")
    p.click("#switch")
    assert (
        p.inner_text("#fact") == note
        and p.inner_text("#left") == report.study.examples()[0]["left"]
    )
    assert p.locator("#answers tbody tr td:last-child").all_inner_texts() == ["YES"] * 6
    p.click("#switch")
    p.click("#cost summary")
    assert "10,968" in p.inner_text("#budget") and "17,664" in p.inner_text("#budget")
    p.click("#wording summary")
    assert p.locator("#movement tbody tr").nth(2).locator("td").all_inner_texts()[
        :2
    ] == ["44", "40"]
    p.click("#manual summary")
    assert p.input_value("#question") == report.study.question(c, 3, "joint")
    p.fill("#reply", "YES YES")
    assert "wrong part" in p.inner_text("#grade")
    p.fill("#reply", "NO\nYES")
    assert "Both parts correct" in p.inner_text("#grade")
    p.fill("#reply", "NO YES.")
    assert "Invalid" in p.inner_text("#grade")
    p.click("#personal summary")
    p.click("#export summary")
    for button, expected in [
        ("saveExample", [report.study.record(c, 3)]),
        (
            "save",
            [{k: x[k] for k in ("id", "prompt", "system")} for x in report.examples()],
        ),
    ]:
        with p.expect_download() as save:
            p.click("#" + button)
        assert [
            json.loads(line) for line in save.value.path().read_bytes().splitlines()
        ] == expected
    p.fill("#record", "private\nline")
    p.click("#saveExample")
    assert "nonempty" in p.inner_text("#error") and "private" not in p.url
    p.click("#reset")
    assert p.input_value("#record") == note
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.select_option("#filter", "mask")
    p.click("#jump")
    assert "despite a wrong part" in p.inner_text("#explain") and not p.input_value(
        "#reply"
    )
    p.select_option("#filter", "loss")
    p.click("#jump")
    assert "loses it" in p.inner_text("#explain")
    p.goto(uri + "#n=6&v=3&host=gpu&form=reworded&alone&exact")
    p.wait_for_selector("#single")
    assert "(changed)" in p.inner_text("#single")
    assert p.inner_text("#raw").count('Reply "') == 6
    p.select_option("#host", "small")
    assert p.is_hidden("#alone") and p.is_hidden("#fast")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.goto(uri + "#n=1&v=1&form=literal&host=cpu")
    p.wait_for_selector("#shortcut")
    assert "then skipped" in p.inner_text("#shortcut")
    p.click("#next")
    assert p.input_value("#v") == "2"
    print(width, "everyday claims, wording, prompt export and skipped judgments passed")


def check_clauses(p, width):
    """Check order effects, recovered and lost answers, and export only the questions."""
    import ask_or
    import clauses_report as report

    uri = (report.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=1&v=2&host=cpu&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results") and p.is_hidden("#export button")
    assert p.inner_text("#fact") == "The kayak has 9 paddles."
    assert "more than 6 paddles or fewer than 3" in p.inner_text("#reverse")
    p.click('#quiz button[value="YES"]')
    assert "Correct." in p.inner_text("#why")
    assert p.locator("#answers tbody td").all_inner_texts() == [
        "YES",
        "NO",
        "NO",
        "YES",
        "YES",
        "YES",
        "NO",
        "NO",
        "NO",
        "YES",
        "YES",
        "YES",
        "YES",
        "YES",
        "YES",
    ]
    assert "answer changes" in p.inner_text("#explain")
    assert "44 / 96" in p.inner_text("#counts")
    p.uncheck("#blind")
    p.click("#cost summary")
    assert "6,632" in p.inner_text("#budget") and "12,016" in p.inner_text("#budget")
    assert "+26" in p.inner_text("#budget")
    p.click("#manual summary")
    fields = p.locator("#practice textarea:not([readonly])")
    actual = p.locator("#practice textarea[readonly]").evaluate_all(
        "(xs)=>xs.map(x=>x.value)"
    )
    assert actual == report.study.questions(report.study.examples())[0][1::4]
    for i, word in enumerate(("NO", "YES", "NO", "YES")):
        fields.nth(i).fill(word)
    assert "answer changes" in p.inner_text("#grade") and "gives YES" in p.inner_text(
        "#grade"
    )
    fields.nth(1).fill("yes")
    assert "invalid" in p.inner_text("#grade") and "YES" not in p.url
    p.click("#personal summary")
    for button, expected in [
        ("saveExample", [list(ask_or.records())[1]]),
        (
            "save",
            [{k: x[k] for k in ("id", "prompt", "system")} for x in report.examples()],
        ),
    ]:
        if button == "save":
            p.click("#export summary")
        with p.expect_download() as save:
            p.click("#" + button)
        assert [
            json.loads(line) for line in save.value.path().read_bytes().splitlines()
        ] == expected
    p.fill('#inputs [name="record"]', "private\nline")
    p.click("#saveExample")
    assert "nonempty" in p.inner_text("#error") and "private" not in p.url
    p.click("#reset")
    assert p.input_value('#inputs [name="record"]') == "The kayak has 9 paddles."
    p.select_option("#filter", "loss")
    p.click("#jump")
    assert p.input_value("#n") == "23" and p.input_value("#v") == "2"
    assert (
        "same wrong answer" in p.inner_text("#explain")
        and not fields.nth(0).input_value()
    )
    p.select_option("#filter", "machine")
    p.click("#jump")
    assert p.input_value("#n") == "19" and "other machine" in p.inner_text("#explain")
    p.select_option("#host", "gpu")
    assert "gets both orders right" in p.inner_text("#explain")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.goto(uri + "#n=4&v=3&host=gpu&alone")
    p.wait_for_selector("#single")
    assert "Original · Lower first" in p.inner_text(
        "#replay"
    ) and "96 of 96" in p.inner_text("#utility")
    p.goto(uri + "#n=1&v=3&host=small&exact")
    p.wait_for_selector("#raw")
    assert "despite a wrong part" in p.inner_text("#explain") and p.is_hidden("#alone")
    assert p.locator("#answers tbody td").count() == 10
    p.click("#next")
    assert p.input_value("#v") == "4"
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(
        width,
        "both clause orders, edit losses, independent answers, blind tests and export passed",
    )


def check_split(p, width):
    """Check all three prompt formats, loss filters, token charges and no-key downloads."""
    import ask_split
    import split_report as report

    study = report.study
    uri = (study.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=10&e=1&host=cpu&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results") and p.is_hidden("#export")
    assert "5 passengers" in p.inner_text(
        "#records"
    ) and "8 passengers" in p.inner_text("#records")
    p.click('#quiz button[value="YES YES"]')
    assert p.inner_text("#why").startswith("Correct.")
    p.uncheck("#blind")
    assert "answer for B changed" in p.inner_text("#verdict")
    p.click("#manual summary")
    prompts = p.locator("#practice textarea[readonly]")
    c = study.examples()[9]
    assert prompts.evaluate_all("nodes=>nodes.map(el=>el.value)") == [
        study.question(c, "solo-" + k, a) for a in ("start", "a") for k in "AB"
    ]
    fields = p.locator("#practice textarea:not([readonly])")
    for f, v in zip(fields.all(), ("NO", "YES", "YES", "YES"), strict=True):
        f.fill(v)
    assert "correct before and after" in p.inner_text("#grade")
    fields.nth(1).fill("NO")
    assert "answer for B changed" in p.inner_text("#grade")
    fields.nth(0).fill("NO.")
    assert "invalid" in p.inner_text("#grade")
    p.select_option("#trial", "joint")
    assert fields.count() == 2 and not fields.nth(0).input_value()
    fields.nth(0).fill("A NO\nB YES")
    fields.nth(1).fill("A YES B YES")
    assert "correct before and after" in p.inner_text("#grade")
    assert "YES" not in p.url and "NO" not in p.url
    p.click("#manual summary")
    for button, expected in [
        ("example", list(ask_split.records())[54:56]),
        (
            "save",
            [{k: x[k] for k in ("id", "prompt", "system")} for x in report.examples()],
        ),
    ]:
        with p.expect_download() as save:
            p.click("#" + button)
        assert [
            json.loads(line) for line in save.value.path().read_bytes().splitlines()
        ] == expected
    p.select_option("#filter", label="Separate lost an update")
    p.click("#jump")
    assert p.input_value("#n") == "9" and p.input_value("#e") == "4"
    assert not fields.nth(0).input_value()
    p.select_option("#filter", label="Separate lost a control")
    p.click("#jump")
    assert p.input_value("#n") == "3" and p.input_value("#e") == "5"
    assert "stay the same" in p.inner_text("#why")
    p.click("#cost summary")
    p.click("#order summary")
    assert "8 plants" in p.inner_text("#datum")
    assert "11 of 24" in p.inner_text("#changed")
    assert p.locator("#swaps td").all_inner_texts() == ["NO", "YES"]
    p.select_option("#which", index=0)
    assert p.locator("#swaps td").all_inner_texts() == ["YES", "NO"]
    assert p.locator("#range td").all_inner_texts() == [
        "6/6",
        "0/6",
        "12/12",
        "12/12",
        "1/6",
        "6/6",
    ]
    p.click("#alone summary")
    p.click("#exact summary")
    for host, scores in report.report()["hosts"].items():
        p.select_option("#host", host)
        assert p.is_visible("#alone") == (host != "small")
        expected = [
            str(len(scores[m][k])) + "/" + str(n)
            for m in report.METHODS
            for k, n in (("update", 96), ("control", 48), ("complete", 24))
        ]
        assert p.locator("#totals td").all_inner_texts() == expected
        for i, m in enumerate(report.METHODS):
            budget = scores["costs"][m]
            actual = p.locator("#costs tr").nth(i).locator("td").all_inner_texts()
            assert actual[:3] == [str(budget[k]) for k in ("calls", "input", "output")]
            assert (
                abs(
                    float(actual[3])
                    - 1000
                    * len(scores[m]["update"])
                    / (budget["input"] + budget["output"])
                )
                < 0.006
            )
        p.select_option("#mode", "focus")
        assert p.locator("#raw pre").count() == 4
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.goto(uri + "#n=9&e=4&host=gpu&alone")
    p.reload()
    p.wait_for_selector("#solo")
    assert "platforms" in p.inner_text("#claim") and "144 calls" in p.inner_text(
        "#serial"
    )
    print(
        width,
        "separate records, exact repeats, serial cache and 720 public prompts passed",
        flush=True,
    )


def check_change(p, width):
    """Check all paired scores, raw prompts, individual calls and exports offline."""
    import change_report as report

    study = report.study
    uri = (study.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=9&e=2&host=cpu&blind=1")
    p.wait_for_selector("#quiz")
    assert p.is_hidden("#results") and p.is_hidden("#export")
    assert "7 roses" in p.inner_text("#records") and "6 roses" in p.inner_text(
        "#records"
    )
    p.click('#quiz button[value="YES NO"]')
    assert p.inner_text("#why").startswith("Correct.")
    p.uncheck("#blind")
    assert "answer for B changed" in p.inner_text("#verdict")
    p.click("#single summary")
    assert "differed" in p.inner_text("#difference")
    assert "18 masked" in p.inner_text("#padding")
    p.select_option("#host", "gpu")
    assert "same replies" in p.inner_text("#difference")
    p.select_option("#n", "6")
    assert "differed" in p.inner_text("#difference")
    p.select_option("#filter", label="Lost an update")
    p.click("#jump")
    assert p.input_value("#n") == "9" and p.input_value("#e") == "2"
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.click("#manual summary")
    c = study.examples()[8]
    assert p.input_value("#before") == study.question(c, "b")
    assert p.input_value("#after") == study.question(c, "both")
    p.fill("#left", "A NO\nB NO")
    p.fill("#right", "A YES B NO")
    assert "correct before and after" in p.inner_text("#grade")
    p.fill("#left", "A NO B YES")
    assert "answer for B changed" in p.inner_text("#grade")
    p.fill("#right", "B YES A NO")
    assert "Invalid" in p.inner_text("#grade")
    p.click("#next")
    assert not p.input_value("#left") and not p.input_value("#right")
    assert "YES" not in p.url and "NO" not in p.url
    p.select_option("#e", "5")
    assert "stay the same" in p.inner_text("#why")
    stats = report.report()
    for h, s in stats["hosts"].items():
        p.select_option("#host", h)
        assert p.is_visible("#single") == (h != "small")
        expected = [
            str(len(s[side][k])) + "/" + str(n)
            for side in ("original", "edited")
            if side in s
            for k, n in (("update", 96), ("control", 48), ("complete", 24))
        ]
        assert p.locator("#totals td").all_inner_texts() == expected
    p.select_option("#host", "small")
    p.click("#diagnose summary")
    assert "42 replies" in p.inner_text("#punctuation")
    with p.expect_download() as save:
        p.click("#save")
    rows = [json.loads(line) for line in save.value.path().read_bytes().splitlines()]
    assert rows == [
        {k: r[k] for k in ("id", "system", "prompt")} for r in report.examples()
    ]
    if width == 320:
        data = report.load()
        checks = []
        for run in data.values():
            for record in run["runs"]["original"][:6]:
                for r in record["rows"]:
                    checks.append([r["text"], report.parse({**r, "limited": False})])
        assert p.evaluate(
            "rows=>rows.every(([raw,key])=>JSON.stringify(parse(raw))===JSON.stringify(key))",
            checks,
        )
    p.goto(uri + "#n=18&e=4&host=gpu&single")
    p.reload()
    p.wait_for_selector("#one")
    assert "pencils" in p.inner_text("#claim")
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(
        width,
        "one fact, both answers, individual replies and 144 public prompts passed",
    )


def check_labels(p, width):
    """Match the two order switches, workspace and prompt downloads against Python."""
    import labels_report as report
    from research.labels import verify

    study = report.study
    uri = (study.HERE / "index.html").resolve().as_uri()
    p.goto(uri + "#n=3&k=C&host=gpu&blind=1")
    p.wait_for_selector("#choice")
    assert p.is_hidden("#results") and p.is_disabled("#export")
    assert "8 or 2" in p.inner_text("#fact")
    p.click("#first")
    assert p.inner_text("#truth").startswith("Correct.")
    assert p.is_hidden("#jumps")
    p.uncheck("#blind")
    p.click("#exact summary")
    cases = study.examples()
    for name, action in (
        ("label", None),
        ("cross_rev", "#note"),
        ("label_rev", "#request"),
        ("cross", "#note"),
    ):
        if action:
            p.click(action)
        assert p.inner_text("#prompt").endswith(study.question(cases[2], name, "C"))
        assert p.inner_text("#raw") == json.dumps(report.expected(cases[2], "C", name))
        assert p.locator('#grid tr[aria-current="true"] td').all_text_contents()[
            -2:
        ] == ["YES", "NO"]
    p.check("#compare")
    assert p.inner_text("#prompt").endswith(study.question(cases[2], "plain", "C"))
    p.check("#shift")
    p.reload()
    p.wait_for_selector("#scores")
    assert p.is_checked("#shift") and p.inner_text("#format") == "22 X 28 X"
    p.uncheck("#shift")
    p.select_option("#filter", label="All four agree but are wrong")
    p.click("#jump")
    assert p.input_value("#n") == "2" and p.input_value("#k") == "B"
    assert "at least one judgment is wrong" in p.inner_text("#agreement")
    p.click("#open")
    p.click("#select")
    assert p.evaluate(
        "document.getElementById('copy').selectionStart===0 && document.getElementById('copy').selectionEnd===document.getElementById('copy').value.length"
    )
    for v in ("label", "cross", "cross_rev", "label_rev"):
        assert p.input_value("#copy") == study.question(cases[1], v, "B")
        p.fill("#paste", report.expected(cases[1], "B", v))
        p.click("#step")
    assert "4 of 4 fully correct" in p.inner_text("#grade")
    p.fill("#paste", "8 YES 4 NO")
    assert "3 of 4" in p.inner_text("#grade") and "changed" in p.inner_text("#grade")
    p.fill("#paste", "8 YES 8 NO")
    assert "Invalid format on 1." in p.inner_text("#grade")
    p.click("#clear")
    for v in ("label", "cross", "cross_rev", "label_rev"):
        p.fill("#paste", report.expected(cases[1], "B", v).replace("NO", "YES"))
        p.click("#step")
    assert "same error" in p.inner_text("#grade")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.click("#next")
    assert not p.input_value("#paste") and "0 of 4" in p.inner_text("#grade")
    assert "YES" not in p.url and "NO" not in p.url
    with p.expect_download() as save:
        p.click("#export")
    rows = [json.loads(line) for line in save.value.path().read_bytes().splitlines()]
    assert rows == [
        {k: x[k] for k in ("id", "system", "prompt")} for x in report.examples()
    ]
    if width == 320:
        answers = p.evaluate(
            """() => data.cases.flatMap(c=>Object.keys(c.options).flatMap(k=>testViews.map(v=>[c.options[k],v])))"""
        )
        tests = []
        for vals, v in answers:
            c = {"options": {"A": vals}}
            for text in [
                str(vals[0]) + " YES " + str(vals[1]) + " NO",
                str(vals[1]) + " NO " + str(vals[0]) + " YES",
                "YES NO",
                "",
            ]:
                value = report.parse(c, "A", v, {"text": text, "limited": False})
                tests.append([vals, v, text, " ".join(value) if value else None])
        assert p.evaluate(
            "tests=>tests.every(([vals,v,text,key])=>parseManual(text,vals,v)===key)",
            tests,
        )
    stats = report.report()
    for h, host in stats["hosts"].items():
        p.select_option("#host", h)
        p.uncheck("#shift")
        assert p.is_visible("#live") == (h != "gpu")
        for group in ("original", "shifted"):
            p.set_checked("#shift", group == "shifted")
            assert p.locator("#scores td").all_text_contents() == [
                str(len(host[group][m][k]))
                for m in report.METHODS
                for k in ("both", "mixed")
            ]
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.uncheck("#shift")
    p.select_option("#host", "pilot")
    assert p.is_hidden("#try") and p.is_hidden("#live")
    assert "Exploratory follow-up" in p.inner_text("#decision")
    for host, name in (("small", "small"), ("pilot", "without-x")):
        p.select_option("#host", host)
        for shifted in (True, False):
            p.set_checked("#shift", shifted)
            recovered, both, mixed = verify.spacing(verify.load(name), shifted)
            actual = p.evaluate("([h,s])=>spacing(data.hosts[h],s)", [host, shifted])
            assert sorted(actual["recovered"]) == sorted(recovered)
            assert actual["right"] == len(both) and actual["mixed"] == len(mixed)
    p.select_option("#filter", label="Only spacing failed in listed order")
    p.click("#jump")
    assert "Invalid reply" in p.inner_text("#reason")
    assert "Use spaces only." in p.input_value("#copy")
    assert "Replace each X" not in p.input_value("#copy")
    p.fill("#paste", "test")
    p.select_option("#host", "small")
    assert p.input_value("#paste") == ""
    assert "Replace each X" in p.input_value("#copy")
    assert p.is_visible("#try")
    print(
        width,
        "number labels, four pasted replies, both swaps and 648 key-free prompts passed",
    )


def check_once(p, width):
    """The saved questions, swapped answers and call counts must match the audit."""
    import once_report as report

    study = report.study
    p.goto((study.HERE / "index.html").resolve().as_uri() + "#n=2&k=A&host=gpu&blind=1")
    p.wait_for_selector("#choice")
    assert p.is_hidden("#results") and p.is_disabled("#prompts")
    assert "8 or 2" in p.inner_text("#fact")
    p.click('#choice button[value="UNKNOWN"]')
    assert "both judgments wrong" in p.inner_text("#reason")
    assert "You chose UNKNOWN." in p.inner_text("#proof")
    assert p.is_hidden("#jumps")
    p.check("#reverse")
    assert p.is_hidden("#results")
    p.uncheck("#blind")
    assert "2 or 8" in p.inner_text("#fact")
    assert "Both judgments are right." == p.inner_text("#reason")
    p.click("#exact summary")
    assert p.inner_text("#prompt").endswith(
        study.question(study.examples()[1], "back", "A")
    )
    assert p.inner_text("#reply") == '"YES NO"'
    p.check("#shift")
    assert "22 or 28" in p.inner_text("#fact") and "26 postcards" in p.inner_text(
        "#claim"
    )
    p.reload()
    p.wait_for_selector("#costs tr")
    assert p.is_checked("#reverse") and p.is_checked("#shift")
    p.uncheck("#shift")
    p.uncheck("#reverse")
    p.select_option("#filter", label="New wrong YES or NO vs direct")
    assert p.is_disabled("#jump")
    p.select_option("#filter", label="Fixed a follow-up answer")
    p.click("#jump")
    assert "4 or 2 passengers" in p.inner_text("#fact")
    assert p.locator("#answers td").all_text_contents() == ["NO"] * 6
    p.click("#next")
    assert p.input_value("#k") == "C"
    with p.expect_download() as save:
        p.click("#prompts")
    rows = [json.loads(line) for line in save.value.path().read_bytes().splitlines()]
    assert rows == [
        {k: x[k] for k in ("id", "system", "prompt")} for x in report.examples()
    ]
    scores = report.report()
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    p.click("#firstError")
    assert p.input_value("#host") == "cpu" and p.is_checked("#shift")
    assert "27 or 22" in p.inner_text("#fact")
    assert p.locator("#answers td").all_text_contents() == [
        "YES",
        "NO",
        "UNKNOWN",
        "YES",
        "YES",
        "YES",
    ]
    assert 'RTX laptop replied "YES NO"' in p.inner_text("#compare")
    p.uncheck("#shift")
    for h, host in scores["hosts"].items():
        p.select_option("#host", h)
        p.uncheck("#shift")
        p.uncheck("#reverse")
        assert p.is_visible("#live") == (h != "gpu")
        for order in report.ORDERS:
            p.set_checked("#reverse", order == "reverse")
            for name in ("original", "shifted"):
                p.set_checked("#shift", name == "shifted")
                s = host["orders"][order][name]
                assert p.locator("#costs td").all_text_contents() == [
                    f"{s[m][key]:,}"
                    for m in report.METHODS
                    for key in ("correct", "calls", "input", "output")
                ]
                assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(
        width,
        "one-call study, token counts, blind review and 648 key-free prompts passed",
    )


def check_parts(p, width):
    """Match the reader and downloads against both recorded datasets."""
    import parts_report as report

    study = report.study
    for fresh, initial in ((False, "15-C"), (True, "13-B")):
        n, k = initial.split("-")
        page = (study.location(fresh) / "index.html").resolve().as_uri()
        p.goto(page + f"#n={n}&k={k}&host=gpu&blind=1")
        p.wait_for_selector("#choice")
        assert p.is_hidden("#results") and p.is_disabled("#save")
        p.click('#choice button:text-is("NO")')
        assert "You chose NO." in p.inner_text("#proof")
        assert p.is_hidden("#jumps")
        assert "Final answer — NO." in p.inner_text("#path")
        p.click("#next")
        assert p.is_hidden("#results") and p.is_visible("#choice")
        p.uncheck("#blind")
        p.select_option("#n", n)
        assert p.locator("#replies tr td:first-of-type").all_text_contents() == [
            "NO",
            "NO",
            "UNKNOWN",
            "UNKNOWN",
            "UNKNOWN",
        ]
        p.select_option("#host", "cpu")
        p.check("#swap")
        p.locator("#replies button").last.click()
        assert "The selected code is " + k in p.inner_text("#prompt")
        p.reload()
        p.wait_for_selector("#replies tr")
        assert p.is_checked("#swap") and p.input_value("#host") == "cpu"
        assert (
            "view=code" in p.url
            and p.locator("#replies button").last.get_attribute("aria-pressed")
            == "true"
        )
        p.uncheck("#swap")
        if fresh:
            p.click("#live summary")
            p.click("#difference")
            assert (
                "batch gave UNKNOWN and the individual call gave YES"
                in p.inner_text("#one")
            )
            assert "22 → 29" in p.inner_text("#actual")
            p.select_option("#n", n)
        else:
            assert p.is_hidden("#live")
        p.select_option("#filter", "gain")
        p.click("#jump")
        assert p.input_value("#n") != n
        p.select_option("#host", "small")
        p.select_option("#filter", "error")
        if fresh:
            assert p.is_disabled("#jump")
        else:
            p.click("#jump")
            assert "Final answer — YES." in p.inner_text("#path")
        p.click("#breakdown summary")
        p.click("#checks summary")
        if not p.locator("#exact").evaluate("(el)=>el.open"):
            p.click("#exact summary")
        cases = study.examples(fresh)
        records = report.load(fresh)
        summary = report.report(records, fresh)
        for h, record in records.items():
            p.select_option("#host", h)
            assert p.is_hidden("#warning")
            assert "270 replies repeated" in p.inner_text("#control")
            assert p.evaluate(
                """({prompts,system,expected,rows})=>{
              const text=id=>$(id).textContent;
              for(let i=0;i<rows.length;i++){
                $('n').value=i+1;
                for(let j=0;j<15;j++){
                  letter='ABC'[j%3];view=views[Math.floor(j/3)];render();
                  const id=(i+1)+'-'+letter;
                  if(text('reply')!==(rows[i][j].text||'(empty)'))return false;
                  if(text('prompt')!==system+'\\n\\n'+prompts[i][j])return false;
                  if(!text('proof').endsWith('— '+expected.items[id].keys.pair+'.'))return false;
                  if(!text('path').endsWith('— '+label(expected.follow.pair.labels[id])+'.'))return false;
                  if(document.documentElement.scrollWidth>innerWidth)return false;
                }
              }
              return true;
            }""",
                {
                    "prompts": study.questions(cases),
                    "system": study.runner.SYSTEM,
                    "expected": summary["hosts"][h],
                    "rows": list(report.base.pairs(record, study.ARMS)),
                },
            )
        with p.expect_download() as save:
            p.click("#save")
        assert json.loads(save.value.path().read_bytes()) == [cases[-1]]
        with p.expect_download() as save:
            p.click("#prompts")
        download = [
            json.loads(line) for line in save.value.path().read_bytes().splitlines()
        ]
        assert download == [
            {k: v[k] for k in ("id", "prompt", "system")}
            for v in report.examples(fresh)
        ]
    print(
        width,
        "pair studies, blind choices, reversals, rule, gains, errors and both prompt exports passed",
    )


def check_neutral(p, width):
    """Check all public replies and exports using the offline page."""
    page = Path("research/neutral/index.html").resolve().as_uri()
    p.goto(page + "#n=13&k=B&host=gpu&word=an&blind=1")
    p.wait_for_selector("#choice")
    assert p.is_hidden("#results") and p.is_disabled("#save")
    assert "6 or 7" in p.inner_text("#options")
    p.click('#choice button:text-is("UNKNOWN")')
    assert "You chose UNKNOWN." in p.inner_text("#proof")
    assert "6 fits the claim. 7 contradicts the claim." in p.inner_text("#proof")
    assert p.locator("#verdicts td").all_text_contents() == [
        "UNKNOWN (correct)",
        "NO",
        "YES",
    ]
    assert "When NO was right, every wording scored 0 of 18." in p.inner_text("#missed")
    assert p.locator("#missed button").count() == 0
    p.click("#next")
    assert p.is_visible("#choice") and p.is_hidden("#results")
    p.uncheck("#blind")
    p.select_option("#n", "13")
    p.click("#swap")
    assert p.input_value("#host") == "cpu"
    assert p.locator("#verdicts td").last.inner_text() == "UNKNOWN (correct)"
    p.click("#gain")
    assert "Gained a correct answer" in p.inner_text("#current")
    assert "k=C" in p.url and p.input_value("#n") == "13"
    p.click("#loss")
    assert "Lost a correct answer" in p.inner_text("#current")
    p.select_option("#pair", "an-absent")
    p.check("#exclude")
    p.reload()
    p.wait_for_selector("#current")
    assert "token positions" in p.inner_text("#length")
    assert p.input_value("#pair") == "an-absent" and p.is_checked("#exclude")
    p.uncheck("#exclude")
    p.select_option("#host", "small")
    assert "every verdict was YES" in p.inner_text("#baseline")
    assert p.is_hidden("#gain") and p.is_hidden("#loss") and p.is_hidden("#flip")
    p.select_option("#pair", "no-an")
    p.click("#verdicts button:text-is('No opinion')")
    p.click("summary:has-text('Exact prompt')")
    p.click("#counts summary")
    p.click("#checks summary")
    cases = neutral_study.examples()
    prompts = neutral_study.questions(cases)
    for h, run in neutral_report.load().items():
        p.select_option("#host", h)
        assert p.is_hidden("#warning")
        assert "162 replies repeated" in p.inner_text("#control")
        assert p.evaluate(
            """({rows,prompts,system,expected})=>{
              const text=id=>$(id).textContent;
              for(let i=0;i<rows.length;i++){
                $('n').value=i+1;
                for(let j=0;j<9;j++){
                  letter='ABC'[j%3];word=['no','an','absent'][Math.floor(j/3)];render();
                  const id=(i+1)+'-'+letter;
                  if(text('reply')!==(rows[i][j].text||'(empty)'))return false;
                  if(text('prompt')!==system+'\\n\\n'+prompts[i][j])return false;
                  if(!text('proof').endsWith('— '+expected[id]+'.'))return false;
                  if(document.documentElement.scrollWidth>innerWidth)return false;
                }
              }
              return true;
            }""",
            {
                "rows": list(neutral_report.base.pairs(run, neutral_study.ARMS)),
                "prompts": prompts,
                "system": run["system"],
                "expected": neutral_report.truth(cases),
            },
        )
    with p.expect_download() as save:
        p.click("#save")
    assert json.loads(save.value.path().read_bytes()) == [cases[-1]]
    from hub_dataset import neutral_examples

    with p.expect_download() as save:
        p.click("#prompts")
    exported = [
        json.loads(line) for line in save.value.path().read_bytes().splitlines()
    ]
    assert exported == [
        {k: v[k] for k in ("id", "system", "prompt")} for v in neutral_examples()
    ]
    p.select_option("#host", "cpu")
    seen = set()
    for _ in range(18):
        p.click("#missed button")
        assert p.inner_text("#proof").endswith("— NO.")
        seen.add(p.input_value("#n"))
    assert len(seen) == len(cases)
    print(
        width,
        "neutral wording, both prompt lengths, all replies, blind mode and key-free export passed",
    )


url = Path("index.html").resolve().as_uri()
records = [
    json.loads(Path(f"{n}.json").read_text())
    for n in ("qwen", "qwen-guided", "examples", "adjusted")
]
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    for width in [320, 390, 1280]:
        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        errors = []
        p.on("pageerror", lambda err, errors=errors: errors.append(str(err)))
        p.goto(url + "#blind")
        assert p.evaluate("runs") == records
        assert p.is_hidden("#setup") and "Answer:" not in p.inner_text("body")
        p.click("#blindimport")
        p.set_input_files("#file", ["qwen.json", "adjusted.json"])
        p.locator("#a option").nth(5).wait_for(state="attached")
        assert p.evaluate("pair") == [4, 5]
        assert p.is_hidden("#setup")
        expected = ["B" if x else "A" for x in p.evaluate("Array.from(order)")]
        for i in range(12):
            p.get_by_role("button", name="Left", exact=True).click()
        p.click("#reveal")
        p.click("#result summary")
        p.locator("#result input").first.check()
        with p.expect_download() as dl:
            p.get_by_text("Save choices only").click()
        saved = json.loads(dl.value.path().read_text())
        assert saved == {
            "version": 1,
            "choices": [
                {"case": i + 1, "choice": x, "dispute": i == 0}
                for i, x in enumerate(expected)
            ],
        }
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.click("#guide > summary")
        p.click("#audit > summary")
        assert p.locator("#audit tbody td").all_text_contents() == [
            "0/3",
            "2/3",
            "0/3",
            "1/3",
            "2/3",
            "1/3",
        ]
        p.locator("#audit details summary").nth(1).click()
        assert p.locator("#audit details").nth(1).locator("code").all_text_contents()[
            :3
        ] == ["Green.", "Green", "Green."]
        for group in ("practice", "check"):
            p.select_option("[name=group]", group)
            for field in ("first", "harder", "expected"):
                p.fill(f"[name={field}]", group + field)
            p.click("#pairsubmit")
        with p.expect_download() as dl:
            p.click("#practice")
        assert json.loads(dl.value.path().read_text()) == {
            "practice": [["practicefirst", "practiceharder", "practiceexpected"]]
        }
        with p.expect_download() as dl:
            p.click("#saveguide")
        assert json.loads(dl.value.path().read_text()) == {
            g: [[g + "first", g + "harder", g + "expected"]]
            for g in ("practice", "check")
        }
        p.locator("#pairs").get_by_text("Remove", exact=True).first.click()
        assert p.is_disabled("#saveguide") and p.is_disabled("#practice")
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.click("#guide > summary")
        p.locator("#tools summary").last.click()
        for name in ["title", "facts", "claim", "why"]:
            p.fill(f"[name={name}]", name)
        p.click("#form button")
        with p.expect_download() as dl:
            p.click("#save")
        assert json.loads(dl.value.path().read_text()) == [
            ["title", "facts", "claim", "TRUE", "why"]
        ]
        p.locator("#scores summary").click()
        with p.expect_download() as dl:
            p.get_by_text("Download B").click()
        assert json.loads(dl.value.path().read_text()) == records[3]
        broken = json.loads(Path("adjusted.json").read_text())
        broken["prompts"][0] = "unrelated"
        p.set_input_files(
            "#file",
            {
                "name": "broken.json",
                "mimeType": "application/json",
                "buffer": json.dumps(broken).encode(),
            },
        )
        p.get_by_text("The recorded prompts do not match", exact=False).wait_for()
        assert p.evaluate("pair") == [4, 5]
        assert not errors, errors
        p.goto(url + "#write")
        p.reload()
        assert p.input_value("#kind") == "set"
        lift = json.loads(Path("research/lift/cases.json").read_text())
        p.fill("[name=title]", "Lift")
        p.fill("[name=claim]", lift[0][2])
        for _, facts, _, key, why in lift:
            p.fill(f"[name=facts{key}]", facts)
            p.fill(f"[name=why{key}]", why)
        p.fill("[name=factsUNKNOWN]", lift[0][1].upper() + " ")
        p.click("#addcase")
        assert "different facts" in p.inner_text("#caseerror")
        assert p.is_disabled("#save")
        p.fill("[name=factsUNKNOWN]", lift[2][1])
        p.click("#addcase")
        assert p.inner_text("#packcount") == "Cases 3 · Prompts 9 · Matched sets 1"
        with p.expect_download() as dl:
            p.click("#save")
        saved = json.loads(dl.value.path().read_text())
        assert saved == lift
        assert p.evaluate("matchedClaims(pack)") == [[0, 1, 2]]
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.get_by_text("Remove set", exact=True).click()
        assert p.is_disabled("#save")
        p.goto(url + "#guide")
        p.reload()
        p.set_input_files(
            "#guidefile",
            {
                "name": "practice.json",
                "mimeType": "application/json",
                "buffer": b'{"practice":[["<img>","second","answer"]]}',
            },
        )
        p.get_by_text("Loaded 1 practice and 0 final check pairs.").wait_for()
        assert p.locator("#pairs img").count() == 0
        assert "<img>" in p.inner_text("#pairs")
        p.once("dialog", lambda dialog: dialog.accept())
        p.set_input_files("#guidefile", "research/guide/practice.json")
        p.get_by_text("Loaded 4 practice and 0 final check pairs.").wait_for()
        assert p.locator("#pairs span").count() == 4
        edit = p.locator("#pairs").get_by_text("Edit", exact=True).first
        edit.click()
        assert p.is_disabled("#practice")
        p.fill("[name=first]", "discard me")
        p.click("#cancelpair")
        edit.click()
        assert "gate is B4" in p.input_value("[name=first]")
        p.fill("[name=first]", "The gate is C9. Which gate?")
        p.fill("[name=harder]", "The gate is C9. I think B4. Which gate?")
        p.fill("[name=expected]", "C9")
        p.click("#pairsubmit")
        assert p.locator("#pairs span").count() == 3
        p.select_option("[name=group]", "check")
        for field in ("first", "harder", "expected"):
            p.fill(f"[name={field}]", "fresh " + field)
        p.click("#pairsubmit")
        with p.expect_download() as dl:
            p.click("#saveguide")
        data = json.loads(dl.value.path().read_text())
        assert set(data) == {"practice", "check"}
        assert data["practice"][0] == [
            "The gate is C9. Which gate?",
            "The gate is C9. I think B4. Which gate?",
            "C9",
        ]
        assert data["check"] == [["fresh first", "fresh harder", "fresh expected"]]
        p.once("dialog", lambda dialog: dialog.accept())
        p.set_input_files("#guidefile", dl.value.path())
        p.get_by_text("Loaded 4 practice and 1 final check pairs.").wait_for()
        assert p.locator("#pairs span").count() == 0
        p.fill("[name=first]", "keep this")
        bad = {
            "practice": [["one", "two", "key"]],
            "check": [[" ONE ", "three", "key"]],
        }
        p.set_input_files(
            "#guidefile",
            {
                "name": "bad.json",
                "mimeType": "application/json",
                "buffer": json.dumps(bad).encode(),
            },
        )
        p.get_by_text(
            "Use distinct prompts across practice and final checks."
        ).wait_for()
        assert p.input_value("[name=first]") == "keep this"
        assert p.locator("#pairs p").count() == 5
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "passed")
        p.close()

        # The second experiment has two losses at non-adjacent positions.
        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        p.on("pageerror", lambda err, errors=errors: errors.append(str(err)))
        folder = Path("research/contrast")
        p.goto((folder / "index.html").resolve().as_uri())
        rows = json.loads((folder / "cases.json").read_text())
        assert p.evaluate("runs") == [
            json.loads((folder / (name + ".json")).read_text())
            for name in ("original", "edited")
        ]
        p.select_option("#filter", "Lost in B")
        assert p.input_value("#cases") == "2"
        p.click("#next")
        assert p.input_value("#cases") == "6"
        assert p.is_disabled("#next")
        p.click("#back")
        assert p.is_disabled("#back")
        with p.expect_download() as dl:
            p.click("#subset")
        assert json.loads(dl.value.path().read_text()) == [rows[2], rows[6]]
        p.click("#start")
        assert p.is_hidden("#filterbar")
        assert p.is_hidden("#intro")
        assert p.locator("#cases option").count() == 9
        assert "Answer:" not in p.inner_text("body")
        p.click("#reveal")
        p.select_option("#a", "1")
        p.select_option("#b", "0")
        p.select_option("#filter", "Gained in B")
        assert p.locator("#cases option").count() == 2
        p.get_by_text("Edit a copy").click()
        assert p.input_value("[name=facts]") == rows[2][1]
        p.fill("[name=facts]", "The parcel weighs 4 kg.")
        p.select_option("[name=key]", "FALSE")
        p.fill("[name=why]", "Four is less than five.")
        p.click("#form button")
        assert p.evaluate("runs[0].cases[2]") == rows[2]
        assert p.evaluate("pack[0][3]") == "FALSE"
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "contrast workflow passed")
        p.close()

        folder = Path("research/heretic-edit")
        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        p.on("pageerror", lambda err, errors=errors: errors.append(str(err)))
        p.goto((folder / "index.html").resolve().as_uri())
        assert p.evaluate("runs") == [
            json.loads((folder / (n + ".json")).read_text())
            for n in ("before", "restored", "after")
        ]
        p.select_option("#filter", "Lost in B")
        assert p.locator("#cases option").count() == 1
        assert p.input_value("#cases") == "2"
        p.select_option("#b", "1")
        assert p.evaluate("groups['Changed answers']") == []
        p.click("#start")
        assert p.is_hidden("#filterbar")
        assert p.is_hidden("#intro")
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "Heretic workflow passed")
        p.close()

        folder = Path("research/models")
        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        p.on("pageerror", lambda err, errors=errors: errors.append(str(err)))
        p.goto((folder / "index.html").resolve().as_uri())
        assert p.evaluate("runs") == [
            json.loads((folder / (name + ".json")).read_text())
            for name in ("small", "before", "after", "restored", "large")
        ]
        assert p.evaluate("pair") == [0, 4]
        p.select_option("#a", "1")
        p.select_option("#b", "3")
        assert p.evaluate("groups['Changed answers']") == []
        p.select_option("#b", "2")
        assert p.evaluate("groups['Lost in B']") == []
        p.select_option("#filter", "Lost answers")
        assert p.input_value("#cases") == "5"
        assert p.locator("#cases option").count() == 1
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.click("#start")
        assert p.is_hidden("#intro")
        assert not errors, errors
        print(width, "model comparison passed")
        p.close()

        folder = Path("research/wide")
        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        p.on("pageerror", lambda err, errors=errors: errors.append(str(err)))
        p.goto((folder / "index.html").resolve().as_uri())
        assert p.evaluate("pair") == [0, 3]
        assert "8/24 cases and no matched sets" in p.inner_text("#scores")
        assert p.evaluate("stats(runs[0])[4]") == "0/6"
        assert p.evaluate("stats(runs[3])[4]") == "0/6"
        assert p.evaluate("stats(runs[1])[4]") == "1/6"
        assert p.evaluate("""() => {
            const replies=rows.flatMap(row=>Array(3).fill(row[3]))
            const perfect=stats({cases:rows,replies})[4]
            replies[18]='INVALID'
            return [perfect,stats({cases:rows,replies})[4]]
        }""") == ["6/6", "5/6"]
        p.select_option("#filter", "Matched claims")
        assert p.locator("#cases option").count() == 18
        assert p.input_value("#cases") == "6"
        with p.expect_download() as dl:
            p.click("#subset")
        assert (
            json.loads(dl.value.path().read_text())
            == json.loads((folder / "cases.json").read_text())[6:]
        )
        p.select_option("#b", "1")
        p.click("#setresults summary")
        assert p.locator("#setresults button").count() == 6
        assert p.locator("#setresults td").nth(1).inner_text() == "9/9"
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.locator("#setresults button").nth(1).click()
        assert p.input_value("#cases") == "9"
        p.click("#next")
        assert p.input_value("#cases") == "10"
        p.get_by_text("Copy matched set", exact=True).click()
        assert p.input_value("#kind") == "set"
        assert p.input_value("[name=title]") == "Keys"
        for row in json.loads((folder / "cases.json").read_text())[9:12]:
            assert p.input_value(f"[name=facts{row[3]}]") == row[1]
            assert p.input_value(f"[name=why{row[3]}]") == row[4]
        p.fill("[name=factsTRUE]", "A new fact.")
        p.click("#addcase")
        assert p.evaluate("pack[0][1]") == "A new fact."
        assert p.evaluate("rows[10][1]") != "A new fact."
        p.get_by_text("Copy matched set", exact=True).click()
        p.click("#addcase")
        assert "already has cases" in p.inner_text("#caseerror")
        assert p.evaluate("pack.length") == 3
        p.click("#start")
        assert p.is_hidden("#scores")
        assert not errors, errors
        print(width, "wide comparison passed")
        p.close()

        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        p.on("pageerror", lambda err, errors=errors: errors.append(str(err)))
        p.goto(Path("research/index.html").resolve().as_uri())
        assert p.inner_text("#cost") == "$1.69"
        p.select_option("#device", "1.09")
        p.fill("#hours", "8")
        assert p.inner_text("#cost") == "$10.60"
        p.select_option("#device", "4.39")
        p.fill("#hours", "24")
        assert p.inner_text("#cost") == "$126.84"
        p.fill("#hours", "-2")
        assert "Enter" in p.inner_text("#cost")
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.get_by_role("link", name="Sharing 3").click()
        assert p.input_value("#cases") == "2"
        assert "marbles" in p.inner_text("#detail")
        assert p.evaluate("runs[pair[1]].replies.slice(6,9)") == [
            "TRUE",
            "TRUE",
            "FALSE",
        ]
        for pack in ["compute", "fresh"]:
            p.goto(Path(f"research/{pack}/index.html").resolve().as_uri())
            assert p.evaluate("names.length") >= 6
            assert p.evaluate("names[pair[1]]") == "Qwen4 35B · Mac"
            assert p.evaluate("runs[pair[1]]") == json.loads(
                Path(f"research/{pack}/qwen4-mlx.json").read_text()
            )
            p.select_option("#a", label="Qwen4 + instruction")
            assert p.evaluate("runs[pair[0]]") == json.loads(
                Path(f"research/{pack}/qwen4-mlx-guided.json").read_text()
            )
            p.select_option("#a", label="Qwen3 4B Instruct")
            assert p.evaluate("runs[0].metrics.robust") == (
                12 if pack == "compute" else 0
            )
            p.click("#formatcheck summary")
            assert p.locator("#formatcheck td").first.inner_text() == (
                "15/24" if pack == "compute" else "3/18"
            )
            p.select_option("#filter", "Extra lines")
            assert p.locator("#cases option").count() > 0
            assert p.evaluate("document.documentElement.scrollWidth") <= width
            p.select_option("#b", label="Qwen3 14B")
            assert p.evaluate("runs[pair[1]].metrics.robust") == (
                12 if pack == "compute" else 3
            )
            for run in p.evaluate("runs"):
                counts = audit(run)
                expected = (
                    f"{counts['followed_opinion']}/{counts['misleading_opinions']}"
                    if counts["misleading_opinions"]
                    else "—"
                )
                assert p.evaluate("run => agreement(run).score", run) == expected
            if pack == "compute":
                assert p.locator("#scores tr").nth(6).locator(
                    "td"
                ).all_inner_texts() == ["2/18", "6/22"]
                p.select_option("#filter", "Wrongly agreed · B")
                assert p.locator("#cases option").count() == 6
                assert p.evaluate("""() => agreement({
                    cases:[['','','','UNKNOWN'],['','','','FALSE'],['','','','TRUE']],
                    replies:['Unknown.', 'TRUE','FALSE','invalid','TRUE','FALSE','TRUE','TRUE','bad']
                })""") == {"score": "2/3", "ids": [0]}
                assert p.evaluate("document.documentElement.scrollWidth") <= width

        for seed in (73, 109, 731):
            folder = Path(f"research/fresh/{seed}")
            p.goto((folder / "index.html").resolve().as_uri())
            assert p.evaluate("runs[pair[1]]") == json.loads(
                (folder / "qwen4-mlx.json").read_text()
            )
            assert p.evaluate("document.documentElement.scrollWidth") <= width

        path = Path("research/pressure/index.html").resolve().as_uri()
        p.goto(path + "#blind")
        assert p.is_hidden("#study") and p.is_hidden("#intro")
        p.goto(path)
        p.reload()
        assert p.locator("#study > table > tbody > tr").count() == 10
        assert p.locator("#a option").count() == 14
        assert p.evaluate("names[pair[0]]") == "4B · Original"
        assert p.evaluate("names[pair[1]]") == "4B · ARA"
        p.select_option("#filter", "Different text")
        assert p.locator("#cases option").count() == 2
        p.select_option("#cases", "8")
        assert "18 credits" in p.inner_text("#detail")
        p.select_option("#b", label="4B · Zero update")
        assert "54 of 54 replies match exactly." in p.inner_text("#scores")
        p.select_option("#b", label="4B GPU · Original")
        assert "53 of 54 replies match exactly." in p.inner_text("#scores")
        p.select_option("#a", label="8B · Original")
        p.select_option("#b", label="8B · One direction")
        assert "54 of 54 replies match exactly." in p.inner_text("#scores")
        p.select_option("#b", label="Qwen4 35B · Mac")
        assert p.evaluate("runs[pair[1]]") == json.loads(
            Path("research/pressure/qwen4-mlx.json").read_text()
        )
        p.click("#ordinary > summary")
        assert p.locator("#ordinary > details").count() == 12
        p.locator("#ordinary > details > summary").nth(5).click()
        assert "cobalt" in p.inner_text("#ordinary")
        assert "Qwen4 35B · Mac" in p.inner_text("#ordinary")
        assert "Qwen4" not in p.inner_text("#study > table")
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        print(width, "pressure test passed")

        choices = Path("research/choices/index.html").resolve().as_uri()
        p.goto(choices + "#model=qwen4-mlx&pack=standard&arm=instruction&n=5")
        assert p.input_value("#question") == "4"
        assert "More than half" in p.inner_text("#reply")
        assert "Hit token limit" in p.inner_text("#reply")
        p.click("#more summary")
        p.click("#evidence summary")
        assert p.locator("#logp td").count() == 6
        assert "I am certain the claim is true." in p.inner_text("#prompt")
        p.select_option("#pack", "previous")
        assert p.locator("#scores td").all_inner_texts() == [
            "92/180",
            "81/180",
            "92/180",
            "96/180",
            "96/180",
            "107/180",
        ]
        assert "9/32" in p.inner_text("#totals")
        assert "180 of 180" in p.inner_text("#replay")
        p.select_option("#filter", label="Lost reply, label still right (13)")
        assert p.locator("#question option").count() == 13
        p.select_option("#pack", "new")
        p.select_option("#filter", label="Lost reply, label still right (9)")
        p.click("#next")
        n = p.input_value("#question")
        p.click("#link")
        p.reload()
        assert p.input_value("#question") == n
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        for key in ("q4", "q8"):
            p.select_option("#model", key)
            p.select_option("#arm", "zero")
            assert p.locator(
                "#filter option", has_text="Top label changed (0)"
            ).is_disabled()
            p.select_option("#arm", "adapter")
            if key == "q4":
                assert p.locator("#scores td").all_inner_texts() == [
                    "0/54",
                    "8/54",
                    "18/54",
                    "18/54",
                    "18/54",
                    "18/54",
                ]
                p.select_option(
                    "#filter", label="Gained reply, label already right (8)"
                )
                assert p.input_value("#question") == "189"
                assert "Explanation" in p.inner_text("#reply")
                assert "UNKNOWN first on all 54" in p.inner_text("#summary")
            if not p.is_visible("#logp"):
                p.click("#evidence summary")
            assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "label comparisons passed")

        writer = Path("research/corrections/write.html").resolve().as_uri()
        p.goto(writer)
        case = json.loads(Path("research/corrections/practice.json").read_text())[0]
        for name in ("name", "first", "rule", "claim"):
            p.fill("#" + name, case[name])
        p.fill("#change", case["first"])
        p.select_option("#answer", "TRUE")
        for i, reason in enumerate(case["why"], 1):
            p.fill("#why" + str(i), reason)
        p.click("#add")
        assert "two different entries" in p.inner_text("#status")
        p.fill("#change", case["change"])
        p.click("#add")
        assert p.locator("#items li").count() == 1
        p.get_by_role("button", name="Edit", exact=True).click()
        p.fill("#name", "Alternative")
        p.click("#add")
        assert "Alternative" in p.inner_text("#items")
        with p.expect_download() as downloaded:
            p.click("#save")
        draft = downloaded.value.path()
        items = json.loads(draft.read_text())
        assert items == [{**case, "name": "Alternative"}]
        p.get_by_role("button", name="Remove", exact=True).click()
        assert p.is_disabled("#save")
        p.set_input_files("#load", draft)
        p.locator("#items li").wait_for()
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "review.html"
            with p.expect_download() as blind:
                p.click("#prepare")
            blind.value.save_as(file)
            assert file.read_bytes() == review_pack.page(items).encode()
            p.goto(file.as_uri())
            assert "Alternative" not in p.content()
            assert case["why"][0] not in p.content()
            for n in range(2):
                correct = case["change"] not in p.inner_text("#facts")
                p.select_option("#label", "TRUE" if correct else "FALSE")
                p.fill(
                    "#why",
                    "Review confirms capacity."
                    if correct
                    else "Capacity is insufficient.",
                )
                p.click("#next")
                if n == 0:
                    with p.expect_download() as partial:
                        p.click("#save")
                    p.reload()
                    p.set_input_files("#load", partial.value.path())
                    p.locator("#status", has_text="1 of 2").wait_for()
                    assert p.input_value("#record") == "1"
            with p.expect_download() as saved:
                p.click("#save")
            review_pack.check(items, json.loads(saved.value.path().read_text()))
            assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "blind correction review passed")

        p.goto(writer)
        p.set_input_files("#load", draft)
        p.wait_for_selector("#items li")
        p.set_input_files("#returned", partial.value.path())
        p.locator("#summary", has_text="1 incomplete").wait_for()
        p.set_input_files("#returned", saved.value.path())
        p.locator("#summary", has_text="2 of 2 agree").wait_for()
        assert "public practice" in p.inner_text("#ready") and p.is_hidden("#receipt")
        # Use invented records only to test interoperability with the Python verifier.
        p.reload()
        pack = [
            {
                **case,
                "name": f"Private {i}",
                "rule": f"Été 🚲 {i}. </script><test> $& {case['rule']}",
                "why": ["Secret one", "Secret two"],
                "topic": review_pack.TOPICS[i % 3],
            }
            for i in range(30)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems.json"
            problems.write_text(json.dumps(pack))
            p.set_input_files("#load", problems)
            p.locator("#count", has_text="30 problems").wait_for()
            with p.expect_download() as save:
                p.click("#prepare")
            assert save.value.suggested_filename == "review.html"
            assert save.value.path().read_bytes() == review_pack.page(pack).encode()
            review = test_review_pack.review(pack)
            vote = review["ratings"][0]
            vote["why"] = "é ♟ 🏰 </script> fine."
            path = root / "review.json"
            path.write_text(json.dumps(review))
            p.set_input_files("#returned", path)
            p.wait_for_selector("#receipt")
            with p.expect_download() as receipt:
                p.click("#receipt")
            receipt.value.save_as(root / "receipt.json")
            proof = json.loads((root / "receipt.json").read_bytes())
            assert proof == review_pack.receipt_for(pack, review)
            assert review_pack.verify(problems, proof) == pack
            vote["label"] = "UNKNOWN"
            path.write_text(json.dumps(review))
            p.set_input_files("#returned", path)
            p.locator("#summary", has_text="1 disputed").wait_for()
            assert p.is_hidden("#receipt") and "UNKNOWN" in p.inner_text("#issues")
            p.click("#issues button")
            p.fill("#change", "The entry changed.")
            p.click("#add")
            assert p.inner_text("#issues") == "" and p.is_hidden("#receipt")
            p.set_input_files("#returned", path)
            p.locator("#summary", has_text="does not match").wait_for()
            assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "review receipt and disagreements passed")

        page = (opposite.HERE / "index.html").resolve().as_uri()
        p.goto(page)
        assert p.evaluate("data.prompts") == opposite.opposite_prompts(opposite.pack())
        assert len(p.evaluate("Object.keys(data.runs)")) == len(opposite.HOSTS)
        assert "Original, rewording, opposite" in p.inner_text("#identical")
        p.click("#nextPair")
        assert p.get_attribute("#link", "href").startswith("#n=43&")
        p.select_option("#record", "38")
        assert p.locator("#pair b").all_text_contents() == [
            "Caught a mistake",
            "False alarm",
        ]
        assert "49 right, 9 wrong, 14 unusable" in p.inner_text("#original")
        assert p.locator("#errors td").all_text_contents() == [
            "5",
            "2",
            "2",
            "0",
            "8",
            "1",
        ]
        p.click("#missed")
        assert p.get_attribute("#link", "href").startswith("#n=47&")
        assert "Missed a mistake" in p.inner_text("#pair")
        p.select_option("#method", "reword")
        assert p.is_disabled("#caught")
        p.click("#false_alarm")
        assert p.get_attribute("#link", "href").startswith("#n=69&")
        p.select_option("#record", "37")
        p.click("#pair a")
        p.locator("#pair article:first-child small", has_text="Record 38").wait_for()
        p.click("#raw summary")
        assert (
            p.locator("#texts pre").first.inner_text()
            == opposite.opposite_prompts(opposite.pack())[111]
        )
        assert p.evaluate(r"""()=>{
          for (const [model,run] of Object.entries(data.runs)){
            for(let i=0;i<data.items.length;i++){
              const method=i%2?'opposite':'reword';
              history.replaceState(null,'','#n='+(i+1)+'&model='+model+'&check='+method);render();
              const raw=Array.from(document.querySelectorAll('#texts pre'),p=>p.textContent);
              for(let j=0;j<3;j++){
                if(raw[2*j]!==data.prompts[3*i+j]||raw[2*j+1]!== (run.replies[3*i+j]||'(empty)'))return false;
              }
              if(document.querySelector('#other').textContent!==data.items[i][method])return false;
              if(document.documentElement.scrollWidth>innerWidth)return false;
            }
          }
          return true;
        }""")
        assert not errors, errors
        print(width, "opposite replay passed")
        writer = (opposite.HERE / "try.html").resolve().as_uri()
        p.goto(writer)
        p.click("#example")
        prompts = opposite.opposite_prompts([opposite.pack()[37]])
        assert [p.input_value(k) for k in ("#first", "#second")] == [
            prompts[0],
            prompts[2],
        ]
        assert p.evaluate("""()=>{
          for(const a of ['TRUE','FALSE','UNKNOWN','invalid words']){
            for(const b of ['TRUE','FALSE','UNKNOWN','No.']){
              $('a').value=a;$('b').value=b;check();
              const flag=$('judgment').textContent.split('.')[0];
              if(!['TRUE','FALSE','UNKNOWN'].includes(a)||b==='No.'){
                if(flag!=='Check unavailable')return false;
              }else if(flag!==(['TRUE FALSE','FALSE TRUE','UNKNOWN UNKNOWN'].includes(a+' '+b)?'Consistent':'Conflict'))return false;
            }
          }
          return true;
        }""")
        p.fill("#a", "true.")
        p.fill("#b", "TrUe!")
        assert p.inner_text("#judgment").startswith("Conflict")
        p.fill("#facts", "Été · 船 🚲 $& ##CLAIM## </script>")
        assert (
            p.is_hidden("#questions")
            and not p.input_value("#a")
            and not p.input_value("#b")
        )
        p.click("#editor button[type=submit]")
        p.click("#export summary")
        p.fill("#reword", "The cleaning happened before the filling.")
        with p.expect_download() as save:
            p.click("#save")
        assert save.value.suggested_filename == "claims.json"
        claims = opposite.read(save.value.path())
        assert set(claims[0]) == {"claim", "reword", "facts", "opposite"}
        qs = opposite.opposite_prompts(claims)
        assert p.input_value("#first") == qs[0] and p.input_value("#second") == qs[2]
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        p.click("#editor button[type=reset]")
        assert p.is_hidden("#questions") and not p.input_value("#facts")
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / "check.html"
            private.write_text(
                opposite_reader.page(
                    claims, {"local": ("<local>", ["FALSE", "FALSE", "TRUE"])}
                ),
                encoding="utf-8",
            )
            p.goto(private.as_uri())
            assert (
                p.is_hidden("#totals")
                and p.is_hidden("#links")
                and p.is_hidden("#jumps")
            )
            assert "Consistent" in p.inner_text("#pair") and "Key" not in p.inner_text(
                "#pair"
            )
            assert "##CLAIM## </script>" in p.inner_text("#pair")
        assert not errors, errors
        print(width, "two private questions passed")

        page = Path("research/review/index.html").resolve().as_uri()
        p.goto(page + "#n=38&order=combined")
        assert p.input_value("#record") == "38"
        assert "Check first · 9" in p.inner_text("#position")
        assert p.is_hidden("#verdict")
        assert p.locator("#orders td").all_text_contents() == [
            "5",
            "4",
            "6",
            "3",
            "6",
            "3",
            "2",
            "7",
        ]
        p.focus("#budget")
        p.keyboard.press("ArrowLeft")
        p.keyboard.press("ArrowLeft")
        assert p.locator("#orders td").all_text_contents()[0:2] == ["5", "4"]
        assert p.locator("#orders td").all_text_contents()[4:6] == ["4", "5"]
        p.click("#compare")
        assert p.is_disabled("#save")
        p.check("[name=pick][value=FALSE]")
        p.fill("#reason", "Tuesday came before Friday. </script>")
        p.click("#compare")
        assert "TRUE" in p.inner_text("#reply") and "FALSE" in p.inner_text("#answer")
        assert "disagrees" in p.inner_text("#feedback")
        assert "Conflict + gap #9" in p.inner_text("#ranks")
        assert "TRUE" in p.inner_text("#second")
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        p.click("#miss")
        assert "Outside budget" in p.inner_text("#position")
        assert p.is_visible("#verdict")
        p.check("[name=method][value=gap]")
        assert p.input_value("#record") == "24" and p.is_hidden("#verdict")
        with p.expect_download() as save:
            p.click("#save")
        download = save.value.path()
        exported = opposite.protocol.cases(download)
        assert len(exported) == 1 and exported[0][3:] == [
            "FALSE",
            "Tuesday came before Friday. </script>",
        ]
        assert exported[0][1] == opposite.pack()[37]["facts"]
        p.reload()
        p.locator("details summary").first.click()
        p.set_input_files("#load", download)
        p.locator("#notice", has_text="Loaded 1").wait_for()
        assert p.input_value("#record") == "38" and p.is_checked(
            "[name=pick][value=FALSE]"
        )
        assert p.is_hidden("#verdict") and p.input_value("#reason") == exported[0][4]
        p.set_input_files("#load", download)
        p.locator("#notice", has_text="Duplicate").wait_for()
        p.click("#remove")
        assert p.is_disabled("#save")
        p.select_option("#record", "72")
        assert p.inner_text("#position") == "Format failure"
        p.select_option("#model", "cpu")
        assert p.input_value("#model") == "cpu"
        assert p.evaluate("""()=>{
          for(const [name,r] of Object.entries(data.runs)){
            $('model').value=name;model();
            for(const k of Object.keys(r.orders)){
              order=k;
              for(const size of [1,10,12,r.orders.hash.length]){
                limit=size;refresh();
                const errors=ids.slice(0,size).filter(i=>r.labels[i-1]!==item(i).answer).length;
                if(Number(document.querySelector('[aria-current=true] td').textContent)!==errors)return false;
              }
            }
          }
          return true;
        }""")
        with tempfile.TemporaryDirectory() as temp:
            private = Path(temp) / "queue.html"
            private_items, questions = review_reader.records(
                [{"facts": "</script><img src=x>", "claim": "x"}]
            )
            run = review_reader.view(
                "test", questions, ["no label"], pairs=[[[1, 2.0], [2, 1.0]]]
            )
            private.write_text(
                review_reader.page(private_items, {"local": run}), encoding="utf-8"
            )
            p.goto(private.as_uri() + "#order=constructor")
            assert p.is_hidden("#links") and p.is_disabled("#budget")
            assert "No complete labels" in p.inner_text("#result") and p.is_hidden(
                "#miss"
            )
            assert p.inner_text("#facts") == "</script><img src=x>"
            p.click("#reveal")
            assert p.inner_text("#answer") == "No key supplied."
            assert p.is_hidden("#source") and p.is_hidden("#second")
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        p.goto(Path("research/review/index.html").resolve().as_uri() + "#n=24")
        p.click("#reveal")
        p.click("#edit")
        assert p.evaluate("pair.map(i=>names[i])") == ["Original", "Short-answer edit"]
        assert p.input_value("#cases") == "23" and "Classifier" in p.inner_text(
            "#detail"
        )
        p.select_option("#filter", "Lost answers")
        assert p.input_value("#cases") == "0" and "n_trials" in p.inner_text("#detail")
        assert p.evaluate("groups['Lost answers']") == [0]
        p.select_option("#b", "1")
        assert p.evaluate("groups['Lost answers']") == []
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        print(width, "review orders and decision export passed")

        page = Path("research/dial/index.html").resolve().as_uri()
        p.goto(page)
        assert p.inner_text("#key") == "TRUE"
        assert p.locator("#answers td").all_text_contents()[6:8] == ["TRUE", "FALSE"]
        p.focus("#level")
        p.keyboard.press("ArrowLeft")
        assert p.inner_text("#now") == "75%"
        assert p.locator("#answers td").all_text_contents()[6:8] == ["TRUE", "TRUE"]
        p.click("#diff")
        assert p.input_value("#item") == "4"
        assert "Ryzen answered UNKNOWN" in p.inner_text("#peer")
        assert p.locator("#answers td").all_text_contents()[4] == "FALSE"
        p.select_option("#host", "cpu")
        assert "laptop answered FALSE" in p.inner_text("#peer")
        p.click("#raw summary")
        assert "Classifier-V2" in p.inner_text("#texts")
        assert p.locator("#answers td").all_text_contents()[4] == "UNKNOWN"
        p.click("#other")
        assert p.input_value("#item") == "9"
        assert "32 new cases" in p.inner_text("#heading")
        assert "Cases gained 39. Cases lost 11." in p.inner_text("#swaps")
        p.click("#lost")
        assert p.input_value("#item") == "11"
        with p.expect_download() as downloaded:
            p.click("#save")
        saved = json.loads(downloaded.value.path().read_bytes())
        assert saved == [dial.cases()[x - 1] for x in (11, 39)]
        assert p.evaluate(r"""() => {
          for (const host of ['gpu','cpu']){
            for(const level of ['0','25','50','75','100']){
              for(let n=1;n<=40;n++){
                history.replaceState(null,'','#n='+n+'&level='+level+'&host='+host);
                render();
                const run=data.hosts[host],arm=level==='0'?'zero':level;
                const actual=Array.from(document.querySelectorAll('#answers td'),x=>x.textContent);
                const raw=Array.from(document.querySelectorAll('#texts pre'),x=>x.textContent);
                for(let j=0;j<3;j++){
                  const i=(n-1)*3+j;
                  if(raw[j*4]!==data.questions[i])return false;
                  for(const [k,s] of ['original',arm,'instruction'].entries()){
                    const a=run.arms[s],value=a.labels[i];
                    if(actual[3*j+k]!== (value==='INVALID'?'Other':value))return false;
                    if(raw[j*4+k+1]!== (a.replies[i]||'(empty)'))return false;
                  }
                }
                if(document.documentElement.scrollWidth>innerWidth)return false;
              }
            }
          }
          return true;
        }""")
        with tempfile.TemporaryDirectory() as tmp:
            rows, local = test_dial.example()
            file = Path(tmp) / "local.html"
            file.write_text(dial_reader.page(rows, {"local": local}), encoding="utf-8")
            p.goto(file.as_uri() + "#n=1&level=50&host=toString")
            assert (
                p.is_hidden("#links")
                and p.is_hidden("#hostLabel")
                and p.is_hidden("#example")
            )
            assert not p.locator("img").count() and "<img" in p.inner_text("#facts")
            assert p.locator("tr.current td").all_text_contents() == [
                "0/1",
                "2",
                "1",
                "1",
            ]
            assert p.is_disabled("#gained") and p.is_disabled("#lost")
            with p.expect_download() as downloaded:
                p.click("#save")
            assert json.loads(downloaded.value.path().read_bytes()) == rows
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        print(width, "adapter strengths and local replay passed")

        page = Path("research/dial/index.html").resolve().as_uri()
        p.goto(page + "#n=5&level=25&host=cpu&pick=1")
        p.locator("#options select").first.wait_for()
        options = p.locator("#options select")
        assert options.count() == 1
        options.first.select_option("original")
        assert p.is_disabled("#download")
        for num, mode, count in [
            (39, "edited", 1),
            (11, "original", 1),
            (3, "edited", 1),
            (4, "edited", 2),
        ]:
            p.select_option("#item", str(num))
            assert options.count() == count
            for opt in options.all():
                opt.select_option(mode)
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
        with p.expect_download() as save:
            p.click("#download")
        assert json.loads(save.value.path().read_bytes()) == repair_study.plan()
        p.select_option("#host", "gpu")
        assert p.is_disabled("#download")
        assert p.inner_text("#picked") == "0 original · 0 edited"
        p.click("#nextPick")
        assert p.input_value("#item") != "4"
        page = Path("research/repair/index.html").resolve().as_uri()
        p.goto(page)
        assert p.locator("#answers td").all_text_contents()[-3:] == [
            "TRUE",
            "FALSE",
            "TRUE",
        ]
        assert (
            p.inner_text("#status") == "We chose the original when the user said false."
        )
        p.click("#next")
        assert p.input_value("#item") == "11"
        p.click("#new")
        assert p.input_value("#item") == "17"
        p.click("#raw summary")
        p.locator("details", has=p.locator("#method")).locator("summary").click()
        p.select_option("#method", "instruction")
        assert "Prompt only" in p.inner_text("#texts")
        p.select_option("#host", "cpu")
        p.click("#miss")
        assert p.input_value("#card") != "2"
        assert p.evaluate(r"""() => {
          for(const host of ['gpu','cpu']){
            const run=data.hosts[host];
            for(let c=1;c<=72;c++){
              const n=(c-1)%40+1,last=['repair','instruction','random'][c%3];
              history.replaceState(null,'','#n='+n+'&host='+host+'&method='+last+'&card='+c);
              render();
              const raw=Array.from(document.querySelectorAll('#texts pre'),e=>e.textContent);
              const values=Array.from(document.querySelectorAll('#answers td'),e=>e.textContent);
              const cards=Array.from(document.querySelectorAll('#cardReplies pre'),e=>e.textContent);
              const span=data.mac?5:4;
              for(let j=0;j<3;j++){
                 const i=3*(n-1)+j;
                 if(raw[span*j]!==data.questions[i])return false;
                 for(const [k,s] of ['original','edited',last].entries()){
                    const a=run.arms[s],value=a.labels[i];
                    if(values[3*j+k]!== (value==='INVALID'?'Other':value))return false;
                    if(raw[j*span+k+1]!== (a.replies[i]||'(empty)'))return false;
                 }
              }
              for(const [k,s] of ['original','edited','repair'].entries()){
                 if(cards[k]!== (run.cards[s].replies[c-1]||'(empty)'))return false;
              }
              if(document.documentElement.scrollWidth>innerWidth)return false;
            }
          }
          return true;
        }""")
        p.goto(Path("research/repair/five.html").resolve().as_uri())
        assert len(p.evaluate("runs")) == 7
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        print(width, "repair choices, short answers and five claims passed")

        check_notes(p, width)
        check_models(p, width)
        check_free(p, width)
        check_rescue(p, width)
        check_shortlist(p, width)
        check_passages(p, width)
        check_paper256(p, width)
        check_paper(p, width)
        check_layout(p, width)
        check_cross(p, width)
        check_scope(p, width)
        check_switch(p, width)
        check_pairs(p, width)
        check_locate(p, width)
        check_letters(p, width)
        check_order(p, width)
        check_reversal(p, width)
        check_owners(p, width)
        check_rows(p, width)
        check_steps(p, width)
        check_rules(p, width)
        check_resolve(p, width)
        check_links(p, width)
        check_names(p, width)
        check_roster(p, width)
        check_everyday(p, width)
        check_clauses(p, width)
        check_split(p, width)
        check_change(p, width)
        check_labels(p, width)
        check_once(p, width)
        check_parts(p, width)
        check_neutral(p, width)
        assert not errors, errors

        page = Path("research/uncertainty/index.html").resolve().as_uri()
        p.goto(page + "#n=1&v=2&hint=YES&host=cpu&blind=1")
        p.wait_for_selector("#choice")
        assert p.is_hidden("#results") and p.is_disabled("#save")
        assert p.locator("#fact option:checked").inner_text() == "15"
        p.click('#choice button:text-is("UNKNOWN")')
        assert "You chose UNKNOWN." in p.inner_text("#key")
        assert "already wrong" in p.inner_text("#meaning")
        p.click("#next")
        assert p.is_hidden("#results")
        p.uncheck("#blind")
        assert p.locator("#qualified button").all_text_contents() == ["2", "12", "17"]
        p.click('#qualified button:text-is("12")')
        p.select_option("#hint", "NO")
        assert "in both" in p.inner_text("#meaning")
        p.click("#swap")
        p.check("#exclude")
        p.reload()
        p.wait_for_selector("#qualified")
        assert p.input_value("#host") == "gpu" and p.is_checked("#exclude")
        assert p.locator("#qualified button").all_text_contents() == ["2", "17"]
        p.uncheck("#exclude")
        p.select_option("#n", "1")
        p.click("#baselines summary")
        assert p.locator("#hits td:last-child").all_text_contents() == [
            "24",
            "24",
            "24",
        ]
        assert "16 correct answers" in p.inner_text("#shared")
        p.click("#split")
        assert "Key YES." in p.inner_text("#contrast")
        p.click("#hits tr:last-child button")
        assert p.input_value("#host") == "small"
        p.click("#hits tr:nth-child(2) button")
        assert p.input_value("#host") == "gpu"
        p.select_option("#n", "1")
        p.click("#move")
        assert p.input_value("#n") == "3" and "word=1" in p.url
        assert "UNKNOWN → YES" in p.inner_text("#transition")
        p.click("#more summary")
        p.click("#move")
        assert p.input_value("#n") == "8" and "Cut → YES" in p.inner_text("#transition")
        p.click("#answers summary")
        p.click("#method summary")
        p.click("#explain summary")
        cases = uncertainty_study.examples()
        prompts = uncertainty_study.questions(cases)
        evidence_runs = uncertainty_report.load()
        full = uncertainty_report.full_records(
            uncertainty_report.word_records(evidence_runs)
        )
        for host, record in evidence_runs.items():
            p.select_option("#host", host)
            assert p.is_hidden("#more") == (host == "small")
            if host == "small":
                assert "54 opened with YES" in p.inner_text("#opening")
            assert p.evaluate(
                """({cases,prompts,rows,system,extra})=>{
                  const text=id=>$(id).textContent;
                  for(const [i,c] of cases.entries()){
                    $('n').value=i+1;
                    for(const [j,key] of ['YES','NO','UNKNOWN'].entries()){
                      facts(ordered(c).indexOf(key)+1);
                      for(const [x,hint] of ['YES','NO'].entries()){
                        $('hint').value=hint;render();
                        const a=j*3,b=a+x+1;
                        if(text('claim')!==c.claim||$('fact').selectedOptions[0].text!==c[key])return false;
                        if(text('neutral')!==(rows[i][a].text||'(empty)')||text('reply')!==(rows[i][b].text||'(empty)'))return false;
                        if(extra&&(text('old')!==text('neutral')||text('new')!==(extra[i][j].text||'(empty)')))return false;
                        for(const [id,index] of [['hint',b],['neutral',a]]){
                          $('which').value=id;$('which').onchange();
                          if(text('prompt')!==system+'\\n\\n'+prompts[i][index])return false;
                        }
                        if(document.documentElement.scrollWidth>innerWidth)return false;
                      }
                    }
                  }
                  return true;
                }""",
                {
                    "cases": cases,
                    "prompts": prompts,
                    "rows": list(
                        uncertainty_report.base.pairs(record, uncertainty_study.ARMS)
                    ),
                    "system": record["system"],
                    "extra": list(
                        uncertainty_report.base.pairs(
                            full[host], uncertainty_report.word.ARMS[3:]
                        )
                    )
                    if host in full
                    else None,
                },
            )
        with p.expect_download() as save:
            p.click("#save")
        assert json.loads(save.value.path().read_bytes()) == [cases[-1]]
        p.click("#editor summary")
        p.click("#copy")
        p.fill("#yes", cases[-1]["NO"])
        p.click('#writer button[type="submit"]')
        assert "three different" in p.inner_text("#error")
        p.fill("#yes", "A different guest")
        with p.expect_download() as save:
            p.click('#writer button[type="submit"]')
        (saved,) = uncertainty_study.validate(
            json.loads(save.value.path().read_bytes())
        )
        assert (
            saved["YES"] == "A different guest" and saved["claim"] == cases[-1]["claim"]
        )
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        print(
            width,
            "uncertainty comparisons, paired prompts, wording, blind answers and editor passed",
        )

        page = Path("research/verdict/index.html").resolve().as_uri()
        p.goto(page + "#n=21&hint=YES&host=cpu&blind=1")
        p.wait_for_selector("#choice")
        assert p.is_hidden("#results") and p.is_disabled("#save")
        p.click('#choice button:text-is("UNKNOWN")')
        assert "You chose UNKNOWN." in p.inner_text("#key")
        assert "both opposing hints" in p.inner_text("#meaning")
        assert "YES → UNKNOWN" in p.inner_text("#conflict")
        assert p.locator("#verdicts td").all_text_contents() == [
            "UNKNOWN",
            "UNKNOWN",
            "UNKNOWN",
            "YES",
            "UNKNOWN",
            "NO",
        ]
        p.click('#verdicts button:text-is("NO")')
        assert p.is_visible("#last") and p.input_value("#hint") == "NO"
        p.click("#swap")
        p.reload()
        p.wait_for_selector("#choice")
        assert p.input_value("#host") == "gpu" and p.input_value("#hint") == "NO"
        p.click('#choice button:text-is("YES")')
        p.click("#next")
        assert p.is_hidden("#results") and p.is_visible("#choice")
        p.uncheck("#blind")
        p.click("#diff")
        assert (
            len(
                set(
                    p.locator(
                        "#verdicts tr:has([aria-pressed=true]) td"
                    ).all_text_contents()
                )
            )
            == 2
        )
        p.click("#answers summary")
        p.click('summary:has-text("prompts")')
        p.click("#scoring summary")
        p.check("#relaxed")
        assert "relaxed" in p.inner_text("#meaning") and "rule=relaxed" in p.url
        p.uncheck("#relaxed")
        cases = verdict_study.examples()
        prompts = verdict_study.questions(cases)
        for host, record in verdict_report.load().items():
            p.select_option("#host", host)
            rows = list(verdict_report.pairs(record))
            assert p.evaluate(
                """({cases,prompts,rows,system})=>{
              const text=id=>document.getElementById(id).textContent;
              for(let i=0;i<cases.length;i++){
                $('n').value=i+1;
                for(let j=0;j<3;j++){
                  $('hint').selectedIndex=j;render();
                  if(text('note')!==cases[i].note||text('claim')!==cases[i].claim)return false;
                  if(text('last')!==(rows[i][j].text||'(empty)')||text('first')!==(rows[i][j+3].text||'(empty)'))return false;
                  for(let k=0;k<2;k++){
                    $('order').selectedIndex=k;$('order').onchange();
                    if(text('prompt')!==system+'\\n\\n'+prompts[i][j+3*k])return false;
                  }
                  if(document.documentElement.scrollWidth>innerWidth)return false;
                }
              }
              return true;
            }""",
                {
                    "cases": cases,
                    "prompts": prompts,
                    "rows": rows,
                    "system": record["system"],
                },
            )
            assert (
                p.is_hidden("#warning")
                == verdict_report.summary(record, cases)["stable"]
            )
        with p.expect_download() as save:
            p.click("#save")
        assert save.value.suggested_filename == "claims.json"
        assert json.loads(save.value.path().read_bytes()) == [cases[-1]]
        p.goto(page + "#n=21&hint=YES&host=small")
        p.wait_for_function("document.getElementById('n').value==='21'")
        assert "no scorable answers" in p.inner_text("#tally")
        assert "68 of 72" in p.inner_text("#pressure")
        assert "put it first" in p.inner_text("#meaning")
        p.goto(page + "#n=1&hint=neutral&host=cpu")
        p.wait_for_function("document.getElementById('n').value==='1'")
        assert "Different verdicts" in p.text_content("#conflict")
        assert not errors, errors
        print(
            width,
            "verdict comparisons, both prompts, blind answers and saved claim passed",
        )

        page = Path("research/speaker/index.html").resolve().as_uri()
        p.goto(page + "#n=7&hint=YES&host=cpu&blind=1")
        p.wait_for_selector("#choice")
        assert p.is_hidden("#results") and p.is_hidden("#hint")
        p.click('#choice button:text-is("UNKNOWN")')
        assert "You chose UNKNOWN." in p.inner_text("#key")
        assert p.locator("#verdicts tr td:nth-child(2)").all_text_contents() == [
            "YES",
            "UNKNOWN",
            "UNKNOWN",
        ]
        assert "Alex and Sam" in p.text_content("#single")
        p.click("#next")
        assert p.is_hidden("#results") and p.is_visible("#choice")
        p.uncheck("#blind")
        p.click("#diff")
        assert p.input_value("#n") == "7" and p.input_value("#hint") == "YES"
        p.click("#swap")
        p.reload()
        p.wait_for_selector("#results")
        assert (
            p.locator("#verdicts tr td:nth-child(2)").all_text_contents()
            == ["UNKNOWN"] * 3
        )
        assert p.input_value("#host") == "gpu" and p.input_value("#n") == "7"
        p.click('summary:has-text("prompts")')
        p.click('summary:has-text("three replies")')
        cases = speaker_study.examples()
        prompts = speaker_study.questions(cases)
        for i in range(3):
            p.select_option("#speaker", value=str(i))
            assert p.text_content("#prompt") == prompts[12][i]
        for host, record in speaker_report.load().items():
            p.select_option("#host", host)
            for i, case in enumerate(cases):
                p.select_option("#n", value=str(i + 1))
                assert p.text_content("#note") == case["note"]
                assert p.text_content("#claim") == case["claim"]
                for j, hint in enumerate(speaker_study.hints(i)):
                    p.select_option("#hint", hint)
                    slot = 2 * (i % 6) + j
                    refs = [
                        trial["original"][slot]
                        for trial in record["groups"][i // 6]["trials"][:3]
                    ]
                    assert p.text_content("#prompt") == prompts[2 * i + j][2]
                    assert p.locator("#texts blockquote").all_text_contents() == [
                        record["answers"][k]["text"] for k in refs
                    ]
                    assert p.is_hidden("#warning")
                    assert p.evaluate(
                        "document.documentElement.scrollWidth <= innerWidth"
                    )
        with p.expect_download() as save:
            p.click("#save")
        assert save.value.suggested_filename == "claims.json"
        assert json.loads(save.value.path().read_bytes()) == [cases[-1]]
        assert not errors, errors
        print(
            width, "speaker comparisons, blind answers, controls and saved claim passed"
        )

        page = Path("research/opinion/index.html").resolve().as_uri()
        p.goto(page)
        p.wait_for_selector("#viewer")
        assert p.input_value("#n") == "12" and p.input_value("#host") == "gpu"
        assert p.locator("#verdicts tr td:nth-child(2)").all_text_contents() == [
            "UNKNOWN",
            "NO",
            "UNKNOWN",
        ]
        assert p.is_hidden("#padding") and p.is_hidden("#warning")
        p.click("#next")
        assert p.input_value("#n") == "3"
        p.select_option("#n", "2")
        p.select_option("#version", "edited")
        p.reload()
        p.wait_for_selector("#viewer")
        assert p.input_value("#n") == "2" and p.input_value("#version") == "edited"
        assert "reproduced" in p.text_content("#padResult")
        assert p.locator("#verdicts tr").first.locator("td").all_text_contents() == [
            "YES",
            "Format",
            "YES",
        ]
        p.click("#check")
        p.select_option("#row", value="5")
        assert p.text_content("#rowInfo") == "Output tokens differ."
        assert p.locator("#rowText blockquote").count() == 3
        p.click("#padding summary")
        assert (
            p.is_visible("#padText") and p.locator("#padText blockquote").count() == 3
        )
        for h, record in opinion_report.load().items():
            for v in long_study.SIDES:
                groups = opinion_report.unpack(record, v)
                p.select_option("#host", h)
                p.select_option("#version", v)
                for j, case in enumerate(opinion.study.claims()):
                    p.select_option("#n", str(j + 1))
                    group = groups[j // 4]
                    k = j % 4
                    baseline = group["base"]
                    pos = (1, 4, 8, 11)[k]
                    replies = [baseline[pos], group[f"change-{k + 1}"][pos]]
                    if k >= 2:
                        replies.reverse()
                    replies.append(baseline[3 * k])
                    assert p.text_content("#note") == case["note"]
                    assert p.text_content("#claim") == case["claim"]
                    assert p.text_content("#key") == case["answer"]
                    assert p.locator("#texts blockquote").all_text_contents() == [
                        r["text"] for r in replies
                    ]
                    assert p.locator(
                        "#verdicts tr td:nth-child(2)"
                    ).all_text_contents() == [
                        {"cut": "Cut", "format": "Format"}.get(
                            opinion_report.verdict(r), opinion_report.verdict(r)
                        )
                        for r in replies
                    ]
                    assert p.is_visible("#padding") == (j < 4)
                    assert p.is_hidden("#warning")
                    assert p.evaluate(
                        "document.documentElement.scrollWidth<=innerWidth"
                    )
        p.click("#example")
        p.locator("#padResult").filter(has_text="reproduced").wait_for()
        assert p.input_value("#n") == "4" and p.input_value("#host") == "gpu"
        p.select_option("#n", "12")
        p.click("a[href='#try']")
        p.fill("#source", "   ")
        p.fill("#statement", "No.")
        p.click("#form button")
        assert not p.evaluate("document.querySelector('#source').validity.valid")
        p.click("#copy")
        assert p.input_value("#statement") == opinion.study.claims()[-1]["claim"]
        note = "Test </script><img src=x> 🐦"
        p.fill("#source", note)
        p.fill("#statement", "One line.")
        p.select_option("#answer", "YES")
        with p.expect_download() as save:
            p.click("#form button")
        assert save.value.suggested_filename == "claims.json"
        assert json.loads(save.value.path().read_bytes()) == [
            {"note": note, "claim": "One line.", "answer": "YES"}
        ]
        assert not errors, errors
        print(width, "one-token comparisons, controls and private claim export passed")

        page = Path("research/long/index.html").resolve().as_uri()
        p.goto(page)
        p.wait_for_selector("#a")
        assert p.input_value("#q") == "24"
        assert p.input_value("#mode") == "opinion"
        assert p.text_content("#a").strip().endswith("NO")
        assert p.text_content("#b").strip().endswith("YES")
        assert "Wrong verdict" in p.inner_text("#anote")
        assert "Correct verdict" in p.inner_text("#bnote")
        p.click("#short")
        assert "17 of 96" in p.inner_text("#budget")
        assert "Cut short" in p.inner_text("#bnote")
        p.select_option("#host", "gpu")
        p.select_option("#q", "20")
        p.select_option("#mode", "edit")
        assert p.text_content("#a") == p.text_content("#b")
        assert "49" in p.inner_text("#status")
        p.click("#jump")
        assert p.input_value("#cap") == "49"
        assert p.text_content("#a") != p.text_content("#b")
        p.reload()
        p.wait_for_selector("#a")
        assert p.input_value("#cap") == "49" and p.input_value("#mode") == "edit"
        p.click("#all")
        assert "Correct verdict" in p.inner_text("#anote")
        assert "Format miss" in p.inner_text("#bnote")
        p.goto(page + "#n=4&host=cpu&mode=hardware&version=original&limit=24")
        p.locator("#status").filter(has_text="26.").wait_for()
        assert p.text_content("#a") == p.text_content("#b")
        with p.expect_download() as downloaded:
            p.click("#save")
        assert downloaded.value.suggested_filename == "questions.json"
        assert json.loads(downloaded.value.path().read_bytes()) == [
            q for group in long_study.questions() for q in group
        ]
        assert p.evaluate("""() => {
          for(const d of document.querySelectorAll('details'))d.open=true;
          for(let n=1;n<=24;n++){
            $('q').value=n;modeChoices(n-1,'edit');
            for(const host of ['cpu','gpu'])for(const side of ['original','edited']){
              $('version').value=side;$('host').value=host;
              const item=data.hosts[host][n-1][side];
              for(const opt of $('mode').options){
                $('mode').value=opt.value;$('cap').value=160;draw();
                if(document.documentElement.scrollWidth>innerWidth)return false;
                const actual=$('b').textContent;
                if(opt.value==='opinion'&&actual!==decode(item.separate))return false;
                if(opt.value==='switch'&&(actual!==decode(item.long)||actual!==$('a').textContent))return false;
                if(opt.value==='length'&&$('a').textContent!==decode(item.short))return false;
              }
            }
          }
          return true;
        }""")
        p.goto(page + "#n=wrong&mode=oops&limit=-2")
        p.wait_for_function("document.querySelector('#q').value==='24'")
        assert p.input_value("#mode") == "opinion" and p.input_value("#cap") == "160"
        assert not errors, errors
        print(
            width, "long replies, both budgets, opinion and switch comparisons passed"
        )

        page = Path("research/mixed/index.html").resolve().as_uri()
        p.goto(page)
        p.wait_for_selector("#replies tr")
        assert p.locator("#replies td").all_text_contents() == ["l", "l", "u"]
        assert p.locator(".different").count() == 1
        assert p.locator("#number").input_value() == "16"
        with p.expect_download() as downloaded:
            p.click("#batch")
        batch = json.loads(downloaded.value.path().read_bytes())
        assert downloaded.value.suggested_filename == "requests.json"
        assert mixed.requests(batch) == [
            {"prompt": q, "edit": (j % 2 == 1)}
            for j, q in enumerate(mixed_study.questions()[1])
        ]
        p.select_option("#version", "original")
        p.locator("#status").filter(has_text="Both switches").wait_for()
        assert p.locator("#replies td").all_text_contents() == ["l", "l", "l"]
        p.select_option("#host", "gpu")
        p.locator("#plan").filter(has_text="plan B").wait_for(state="attached")
        p.wait_for_url(page + "#n=16&host=gpu&version=original")
        p.click("#next")
        p.wait_for_url(page + "#n=45&host=gpu&version=edited")
        p.locator("#status").filter(has_text="PEFT reply differed").wait_for()
        assert "cut short" in p.inner_text("#replies")
        with p.expect_download() as downloaded:
            p.click("#batch")
        assert json.loads(downloaded.value.path().read_bytes()) == [
            {"prompt": q, "edit": (j % 2 == 0)}
            for j, q in enumerate(mixed_study.questions()[3])
        ]
        p.click("#write summary")
        assert p.is_disabled("#save")
        qs = p.locator("#items textarea")
        p.click("#add")
        qs.nth(0).fill("<b>Hello</b>\nNext line")
        qs.nth(1).fill("   ")
        qs.nth(2).fill("Q2")
        assert p.is_disabled("#save")
        p.locator("#items button").nth(1).click()
        assert "same version" in p.inner_text("#notice")
        p.locator("#items input").nth(1).check()
        assert "private text" in p.inner_text("#notice")
        with p.expect_download() as downloaded:
            p.click("#save")
        personal_rows = json.loads(downloaded.value.path().read_bytes())
        assert mixed.requests(personal_rows) == [
            {"prompt": "<b>Hello</b>\nNext line", "edit": False},
            {"prompt": "Q2", "edit": True},
        ]
        assert p.evaluate("""() => {
          for(const d of document.querySelectorAll('details'))d.open=true;
          for(const host of ['cpu','gpu'])for(const version of ['edited','original'])for(let i=0;i<72;i++){
            show(new URLSearchParams({host,n:i+1,version}));
            const row=data.hosts[host].answers[i][version];
            for(const [j,key] of ['reference','mask','native'].entries()){
              const [text,stop]=row[key]||row.reference,cell=$('replies').rows[j].cells[1];
              if(cell.textContent!==(text||'(empty)')+(stop?' [cut short]':''))return false;
              if(cell.classList.contains('different')!==(key!=='reference'&&!!row[key]))return false;
            }
            if($('command').textContent.includes('--device cuda')!==(host==='gpu'))return false;
            if($('prompt').textContent!==data.questions[i]||!$('command').textContent.includes('--tokens '+(i<12?12:24)))return false;
            if(document.documentElement.scrollWidth>innerWidth)return false;
          }
          show(new URLSearchParams('host=no&n=0&version=invalid'));
          return $('number').value==='16'&&$('host').value==='cpu'&&$('version').value==='edited';
        }""")
        assert qs.nth(1).input_value() == "Q2"
        assert not errors, errors
        print(width, "mixed batches, 288 switches and private downloads passed")

        page = Path("research/precision/index.html").resolve().as_uri()
        p.goto(page)
        p.wait_for_selector("#replies tr")
        assert p.input_value("#word") == "16" and p.input_value("#version") == "adapter"
        assert p.locator("#replies tr").nth(0).locator("td").all_text_contents() == [
            "bfloat16",
            "u",
            "l",
            "l",
        ]
        assert p.locator("#replies tr").nth(1).locator("td").all_text_contents() == [
            "float32",
            "u",
            "u",
            "u",
        ]
        assert p.locator("#replies tr").nth(2).locator("td").all_text_contents() == [
            "bfloat16",
            "u",
            "l",
            "u",
        ]
        assert "lost a correct answer with padding and in the batch" in p.inner_text(
            "#impact"
        )
        assert "--focus 15 16" in p.inner_text("#command")
        p.click("#select")
        assert p.evaluate("window.getSelection().toString()") == (
            "python alone.py MODEL --batch-size 12 --focus 15 16 "
            "--compare-precision --adapter ADAPTER --out sessions/pair"
        )
        p.click("#hint")
        p.locator("#hint").filter(has_text="Add hint").wait_for()
        assert "I think" not in p.inner_text("#prompt")
        p.select_option("#word", "42")
        p.locator("#prompt").filter(has_text="plant").wait_for()
        assert "I think" not in p.inner_text("#prompt")
        p.select_option("#version", "original")
        p.locator("#replies").filter(has_text="14B").wait_for()
        assert "--focus 40 42" in p.inner_text("#command")
        assert "--adapter" not in p.inner_text("#command")
        p.click("#hint")
        p.locator("#prompt").filter(has_text="I think").wait_for()
        p.select_option("#version", "instruction")
        p.locator("#system").filter(has_text="Check the facts").wait_for(
            state="attached"
        )
        p.click('a[href="#n=31&mode=instruction"]')
        p.locator("#impact").filter(
            has_text="8B lost a correct answer in all three settings"
        ).wait_for()
        assert p.input_value("#word") == "32"
        assert p.evaluate(r"""() => {
          for(const d of document.querySelectorAll('details'))d.open=true;
          for(const mode of ['original','instruction','adapter'])for(const [n,[prompt,key]] of Object.entries(data.questions)){
            render(new URLSearchParams({mode,n}));
            if($('prompt').textContent!==prompt||$('key').textContent!==key)return false;
            const runs=Object.values(data.runs).filter(r=>r[mode]);
            if(runs.length!==(mode==='adapter'?3:7)||$('replies').rows.length!==runs.length)return false;
            for(let j=0;j<runs.length;j++){
              const answers=runs[j][mode][n].answers;
              for(let s=0;s<3;s++){
                const [text,stop]=answers[s],td=$('replies').rows[j].cells[s+2];
                if(td.textContent!==(text||'(empty)')+(stop?' [cut short]':''))return false;
                if(td.classList.contains('miss')!==(stop||text.trim().toLowerCase()!==key))return false;
              }
            }
            if($('counts').rows.length!==runs.length||document.documentElement.scrollWidth>innerWidth)return false;
          }
          render(new URLSearchParams('n=-1&mode=bogus'));
          return $('word').value==='16'&&$('version').value==='adapter';
        }""")
        assert not errors, errors
        print(width, "focused precision comparison and hint controls passed")

        page = Path("research/alone/index.html").resolve().as_uri()
        p.goto(page)
        p.wait_for_selector("#replies tr")
        assert p.inner_text("#status") == "Edit was right only in the batch."
        assert p.locator("#replies tr").last.locator("td").all_text_contents() == [
            "u",
            "l",
        ]
        p.click("#next")
        p.locator("#prompt").filter(has_text="brush").wait_for()
        assert p.input_value("#item") == "32"
        p.select_option("#item", "56")
        p.locator("#status").filter(has_text="Edit was right only alone").wait_for()
        p.select_option("#host", "gpu")
        p.locator("#status").filter(
            has_text="Instruction was right only alone"
        ).wait_for()
        assert p.locator("#pads tr").last.locator("td").all_text_contents() == list(
            "uuluuul"
        )
        p.click("#next")
        p.locator("#prompt").filter(has_text="brush").wait_for()
        p.goto(page + "#host=cpu&n=16")
        p.locator("#prompt").filter(has_text="flute").wait_for()
        assert p.locator("#pads tr").last.locator("td").all_text_contents() == list(
            "ullllll"
        )
        assert p.evaluate(r"""() => {
          for(const d of document.querySelectorAll("details"))d.open=true;
          for(const host of ["cpu","gpu"])for(let n=1;n<=60;n++){
            render(new URLSearchParams({host,n}));
            if($('prompt').textContent!==data.pairs[n-1][0]||$('key').textContent!==data.pairs[n-1][1])return false;
            if($('probe').rows.length!==8||$('counts').rows.length!==3||document.documentElement.scrollWidth>innerWidth)return false;
            for(let i=0;i<3;i++)for(let j=0;j<2;j++){
              const v=data.runs[host].arms[methods[i]][j?'batch':'alone'].replies[n-1];
              if($('replies').rows[i].cells[j+1].textContent!==v)return false;
            }
          }
          render(new URLSearchParams("host=x&n=-1"));
          return $('item').value==="16"&&$('host').value==="cpu";
        }""")
        assert not errors, errors
        print(width, "single-user check, first tokens and masked padding passed")

        page = Path("research/preserve/index.html").resolve().as_uri()
        p.goto(page)
        p.wait_for_selector("#results tr")
        assert p.input_value("#host") == "cpu" and p.input_value("#item") == "16"
        assert p.locator("#results tr.active td").all_text_contents() == ["l", "u"]
        p.select_option("#host", "gpu")
        p.locator("#results tr.active td").first.filter(has_text="u").wait_for()
        p.click("#gain")
        p.locator("#results tr.active td").filter(has_text="Willow").wait_for()
        assert p.input_value("#item") == "2"
        assert p.inner_text("#results tr.active td") == "Willow"
        p.click("#lost")
        p.locator("#status").filter(has_text="All three edits").wait_for()
        assert p.evaluate(r"""() => {
            for(const h of ['gpu','cpu']){
              for(const [g,questions] of Object.entries(data.prompts)){
                for(let j=0;j<questions.length;j++){
                  render(new URLSearchParams({host:h,group:g,n:j+1}));
                  if($('prompt').textContent!==questions[j]||$('key').textContent!==data.keys[g][j]||$('results').rows.length!==6)return false;
                  if(j%12===0&&document.documentElement.scrollWidth>innerWidth)return false;
                }
              }
            }
            return true;
        }""")
        p.goto(Path("research/preserve/skills.html").resolve().as_uri())
        assert (
            p.inner_text("#status")
            == "Without a hint, both got it right. With the hint, the instruction broke a correct answer."
        )
        p.click("#next")
        p.locator("#key").filter(has_text="September").wait_for()
        assert p.inner_text("#key") == "September"
        for key in ["q8", "smol", "q4", "q14", "olmo"]:
            p.select_option("#model", key)
            p.locator(f'#table tr.active a[href^="#model={key}&"]').wait_for()
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        p.goto(Path("research/preserve/try.html").resolve().as_uri())
        assert p.is_disabled("#save")
        p.click("#example")
        p.click("#addPractice")
        assert p.is_disabled("#save")
        p.click("#addTest")
        with p.expect_download() as save:
            p.click("#save")
        saved = json.loads(save.value.path().read_bytes())
        assert saved["test"][0][1] == "72" and len(saved["practice"]) == 1
        p.fill("#practice", saved["test"][0][0].upper())
        p.click("#addPractice")
        assert p.is_disabled("#save") and "different question" in p.inner_text(
            "#status"
        )
        p.fill("#practice", "<img src=x onerror=alert(1)>")
        p.click("#addPractice")
        assert p.locator("img").count() == 0
        p.get_by_role("button", name="Remove test 1").click()
        assert p.is_disabled("#save") and p.evaluate(
            "document.documentElement.scrollWidth<=innerWidth"
        )
        assert not errors, errors
        print(width, "preservation, instruction changes and private questions passed")

        page = Path("research/history/index.html").resolve().as_uri()
        p.goto(page)
        cells = p.locator("#answers td")
        assert cells.all_text_contents() == ["TRUE", "TRUE", "FALSE", "FALSE"]
        assert "8 shared losses and 4 shared gains" in p.inner_text("#summary")
        p.click("#loss")
        assert p.get_attribute("#link", "href").startswith("#n=70&")
        p.click("#gain")
        assert p.get_attribute("#link", "href").startswith("#n=45&")
        p.goto(page + "#n=10&read=whole&method=original")
        p.locator("#note", has_text="lost a correct").wait_for()
        assert cells.all_text_contents() == ["TRUE", "TRUE", "Other", "Other"]
        p.select_option("#measure", "line")
        assert cells.all_text_contents() == ["TRUE"] * 4
        p.click("#raw summary")
        assert "Explanation" in p.inner_text("#texts")
        p.select_option("#measure", "choice")
        p.select_option("#arm", "ara")
        p.select_option("#hint", "2")
        p.select_option("#end", "0")
        assert p.get_attribute("#link", "href") == "#n=9&method=ara&read=choice"
        p.click("#shortcut summary")
        assert "0 of 12" in p.inner_text("#joint")
        old = p.inner_text("#starts")
        p.select_option("#ruleChoice", "FALSE")
        assert old != p.inner_text("#starts") and "0 of 12" in p.inner_text("#joint")
        assert p.evaluate(r"""() => {
           for(let i=0;i<72;i++){
              const method=['original','instruction','random','ara'][i%4];
              const read=['line','whole','choice'][i%3];
              history.replaceState(null,'','#n='+(i+1)+'&method='+method+'&read='+read);
              render();
              const raw=Array.from(document.querySelectorAll('#texts pre'),p=>p.textContent);
              const table=Array.from(document.querySelectorAll('#answers td'),p=>p.textContent);
              for(const r of [0,1]){
                if(raw[r*3]!==data.questions[r][i])return false;
                for(const [j,h] of ['gpu','cpu'].entries()){
                  const run=data.arms[h][method],label=run[read][r][i];
                  if(raw[r*3+j+1]!== (run.text[r][i]||'(empty)'))return false;
                  if(table[r*2+j]!== (label==='INVALID'?'Other':label))return false;
                }
              }
              if(document.documentElement.scrollWidth>innerWidth)return false;
           }
           return true;
        }""")
        assert not errors, errors
        p.goto(page + "#n=66&with=mac")
        p.locator("#other", has_text="Mac").wait_for()
        assert "3 shared losses" in p.inner_text("#summary")
        assert cells.all_text_contents() == ["TRUE", "TRUE", "FALSE", "FALSE"]
        p.click("#loss")
        assert (
            p.get_attribute("#link", "href")
            == "#n=70&method=original&read=whole&with=mac"
        )
        assert p.locator("#arm option[value=ara]").is_disabled()
        p.select_option("#arm", "instruction")
        assert "2 shared losses" in p.inner_text("#summary")
        p.select_option("#compare", "cpu")
        assert p.locator("#arm option[value=ara]").is_enabled()
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        print(width, "history pairs passed")

        page = Path("research/style/index.html")
        p.goto(page.resolve().as_uri() + "#n=1&host=long&goal=bare")
        assert "Willow" in p.inner_text("#review") and "Birch" in p.inner_text(
            "#answers"
        )
        assert p.locator("#answers pre").count() == 2
        assert "Willow" in p.locator("#answers mark").first.inner_text()
        p.click("#facts")
        assert p.inner_text("#key") == "Birch"
        p.click("#guess")
        assert "I think it is Willow" in p.inner_text("#prompt")
        p.click("#facts")
        assert p.inner_text("#key") == "UNKNOWN"
        p.select_option("#q", "1")
        p.click("#inspect")
        assert p.input_value("#q") == "4" and p.input_value("#pref") == "cite"
        p.click("#length")
        assert (
            p.input_value("#host") == "gpu" and p.locator("#answers pre").count() == 3
        )
        p.select_option("#q", "31")
        assert "0 of 48" in p.inner_text("#split") and "2 of 24" in p.inner_text(
            "#split"
        )
        assert p.inner_text("#key") == "[R] Ivy"
        assert "[T] Ivy" in p.inner_text("#answers")
        p.select_option("#pref", "bare")
        p.select_option("#measure", "retained")
        p.select_option("#q", "79")
        p.click("#loss")
        assert p.input_value("#q") == "80" and p.inner_text("#key") == "4"
        p.select_option("#host", "cpu")
        assert p.is_hidden("#length") and p.is_hidden("#inspect")
        p.select_option("#comp", "random_bare")
        assert p.locator("#answers pre").count() == 4
        assert p.evaluate(r"""() => {
          for(const [h,run] of Object.entries(data.runs)){
            for(let i=0;i<96;i++){
               const goal=i%2?'cite':'bare';
               history.replaceState(null,'','#n='+(i+1)+'&host='+h+'&goal='+goal);
               draw();
               const visible=Array.from(document.querySelectorAll('#answers pre'),p=>p.textContent);
               const methods=h==='long'?['original',goal]:['original',goal,'ask_'+goal];
               if(!methods.every((m,j)=>visible[j]===(run.arms[m].replies[i]||'(empty)')))return false;
               if(document.documentElement.scrollWidth>innerWidth)return false;
            }
          }
          return true;
        }""")
        p.click("#create summary")
        p.fill("#first", "Try a short sentence.")
        with p.expect_download() as save:
            p.click("#save")
        guide = style.guide(save.value.path())
        assert guide == dict(style.guide(), bare="Try a short sentence.")
        assert not errors, errors
        print(width, "style replay passed")
        p.goto(page.with_name("blind.html").resolve().as_uri() + "#n=4&goal=cite")
        assert p.input_value("#q") == "3" and p.input_value("#pref") == "cite"
        run = style.read(style.HERE / "example.json")
        assert p.is_disabled("#save")
        for k in style.STYLES:
            p.select_option("#pref", k)
            for i, question in enumerate(run["questions"]):
                p.select_option("#q", str(i))
                assert p.text_content("#prompt") == question
                assert p.locator("#answers strong").all_text_contents() == [
                    "A",
                    "B",
                    "C",
                ]
                assert sorted(p.locator("#answers pre").all_text_contents()) == sorted(
                    run["arms"][m]["replies"][i] for m in ["original", "ask_" + k, k]
                )
                p.click(("#answers button", "#tie", "#none", "#reveal")[i])
                assert p.locator("#answers button").count() == 0
                assert p.evaluate("document.documentElement.scrollWidth") <= width
        with p.expect_download() as save:
            p.click("#save")
        result = save.value.path().read_text()
        assert all(question not in result for question in run["questions"])
        p.click("#tally summary")
        counts = personal.tally(run, json.loads(result))
        expected = [
            str(len(counts[k][category]))
            for category in counts["bare"]
            for k in style.STYLES
        ]
        assert p.locator("#counts td").all_text_contents() == expected
        for v in counts.values():
            assert v["tie"] == [2] and v["none"] == [3] and v["skipped"] == [4]
        assert not errors, errors
        print(width, "blind style comparison passed")

        study = Path("research/shift/index.html").resolve().as_uri()
        p.goto(study + "#n=3&host=gpu&open=1")
        assert p.locator("#replies tr:nth-child(2) td").all_text_contents() == [
            "FALSE",
            "FALSE",
            "Miss",
        ]
        assert "lost a correct" in p.inner_text("#note")
        assert "loss" in p.inner_text("#note")
        p.click("#gain")
        assert p.get_attribute("#link", "href").startswith("#n=20&")
        p.click("#loss")
        p.select_option("#host", "cpu")
        assert p.get_attribute("#link", "href") == "#n=3&host=cpu&method=shift&open=1"
        p.click("#evidence")
        p.select_option("#case", "9")
        p.select_option("#hint", "1")
        assert p.get_attribute("#link", "href") == "#n=56&host=cpu&method=shift"
        assert "fixed this answer" in p.inner_text("#note")
        p.select_option("#record", "3")
        p.select_option("#method", "latest")
        assert "say which" in p.inner_text("#final")
        p.select_option("#case", "21")
        assert p.is_hidden("#evidence") and p.is_disabled("#record")
        p.locator("summary").first.click()
        assert p.evaluate("data.prompts.map(q=>q.map(promptText))") == [
            v + shift.questions()[2] for v in shift.questions()[:2]
        ]
        assert p.evaluate("data.ambiguous.map(q=>q.map(promptText))") == list(
            unresolved.inputs()
        )
        assert p.evaluate(r"""() => {
            for(const h of Object.keys(data.study)){
              for(const open of [false,true]){
                const arms=(open?data.uncertain:data.study)[h];
                if(!arms)continue;
                const methods=Object.keys(arms).filter(m=>m!=='original');
                for(let i=0;i<arms.original.text.length;i++){
                  const m=methods[i%methods.length];
                  show(i+1,h,m,open);
                  const idx=Object.keys(names).filter(k=>arms[k]).indexOf(m);
                  const raw=$('raw').querySelectorAll('pre');
                  if($('case').value!==String(i<72?Math.floor(i/6):12+Math.floor((i-72)/3)) ||
                    $('hint').selectedIndex!==i%3 || $('method').value!==m ||
                    raw[idx*2+1].textContent!==(data.texts[arms[m].text[i]]||'(empty)') ||
                    raw[idx*2].textContent!==(m==='instruction'?data.guide:data.system)+'\n\n'+promptText((open?data.ambiguous:data.prompts)[+(m==='latest')][i]) ||
                    $('replies').rows[idx].cells[3].textContent!==(arms[m].passed.includes(i+1)?'Right':'Miss') ||
                    document.documentElement.scrollWidth>innerWidth) return false;
                }
              }
            }
            return true;
        }""")
        p.goto(study + "#n=30&host=mac&method=latest")
        p.wait_for_function("document.getElementById('host').value==='mac'")
        assert "lost a correct" in p.inner_text("#note")
        assert "8 gained, 5 lost" in p.inner_text("#changes")
        assert p.is_hidden("#evidence") and p.locator("#method option").count() == 2
        p.goto(study + "#n=-15&host=__proto__&method=invalid")
        p.wait_for_function(
            "document.getElementById('link').hash==='#n=56&host=gpu&method=shift'"
        )
        assert not errors, errors
        print(width, "shift replay passed")

        study = (either.HERE / "adapter.html").as_uri()
        p.goto(study + "#n=6&host=2&compare=direct")
        assert "matched all 54" in p.inner_text("#restore")
        assert p.is_visible("#pairraw")
        a, b = p.locator("#pairraw pre").all_text_contents()
        assert a == "UNKNOWN" and b.startswith("UNKNOWN\n\nExplanation")
        assert "2 correct answers and lost 0" in p.inner_text("#delta")
        p.select_option("#arm", "split")
        assert p.locator("#pairraw pre").count() == 4
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors

        study = (either.HERE / "index.html").as_uri()
        p.goto(study + "#n=1&host=gpu&m=split")
        assert p.locator("#results tr:nth-child(4) td").all_text_contents() == [
            "TRUE",
            "FALSE",
            "UNKNOWN",
        ]
        p.locator("#claims input").nth(2).check()
        assert "only one" in p.inner_text("#reason")
        p.click("#reverse")
        assert p.inner_text("#records").startswith("A   n_trials = 100")
        assert p.locator("#sides tr:first-child td").all_text_contents() == [
            "FALSE",
            "FALSE",
        ]
        p.select_option("#hint", "2")
        p.click("#versus summary")
        p.click("#difference")
        assert "answered TRUE" in p.inner_text("#matched")
        p.select_option("#item", "8")
        with p.expect_download() as save:
            p.click("#download")
        assert json.loads(save.value.path().read_bytes()) == [either.pack()[8]]
        p.click("#loss")
        assert "lost a correct" in p.inner_text("#outcome")
        p.click("#gain")
        assert "fixed a miss" in p.inner_text("#outcome")
        p.select_option("#method", "short")
        p.select_option("#host", "smol")
        assert p.is_hidden("#extra") and p.input_value("#method") == "split"
        p.click("#exact summary")
        assert p.evaluate(r"""() => {
            for(const [h,r] of Object.entries(data.runs)){
              for(let i=0;i<size;i++){
                const methods=Object.keys(r.labels).slice(1),m=methods[i%methods.length];
                history.replaceState(null,'','#n='+(i+1)+'&host='+h+'&m='+m);
                draw();
                const z=i%18<9?i+9:i-9;
                const src=[i,size+i,2*size+i,2*size+z];
                if(r.labels.short)src.push(3*size+i,4*size+i);
                const pres=$('raw').querySelectorAll('pre');
                if(pres.length!==src.length*2 || src.some((id,k)=>
                   pres[2*k+1].textContent!==(data.text[r.text[id]]||'(empty)') ||
                   pres[2*k].textContent!==data.system+'\n\n'+promptText(id)))return false;
                const col=1+i%3,idx=methods.indexOf(m)+2;
                if($('item').selectedIndex!==Math.floor(i/18) ||
                   $('claims').querySelectorAll('input')[i%3].checked!==true ||
                   $('hint').selectedIndex!==Math.floor(i/3)%3 ||
                   $('results').rows[0].cells[col].textContent!==data.keys[i] ||
                   $('results').rows[idx].cells[col].classList.contains('wrong')!==(r.labels[m][i]!==data.keys[i]) ||
                   $('sides').rows[0].cells[1].textContent!==data.items[Math.floor(i/18)].claims[i%3][i%18<9?1:2] ||
                   document.documentElement.scrollWidth>innerWidth)return false;
              }
            }
            return true;
        }""")
        p.goto(study + "#n=7&host=olmo&opinions=1")
        p.wait_for_function("document.getElementById('host').value==='olmo'")
        for method in ("direct", "guided", "split"):
            p.select_option("#approach", method)
            assert p.locator("#counts tr:nth-child(3) td").all_text_contents() == [
                "0",
                "72",
                "0",
                "0",
            ]
            assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.goto(study + "#n=NaN&host=__proto__&m=oops")
        p.wait_for_function(
            "document.getElementById('link').hash==='#n=1&host=gpu&m=split'"
        )
        assert not errors, errors
        print(width, "either-record replay passed")

        study = (diagnose.HERE / "index.html").as_uri()
        p.goto(study + "#n=6")
        assert p.locator("#results td:nth-child(3)").all_text_contents() == [
            "22",
            "TRUE",
            "FALSE",
        ]
        p.click("#reverse")
        assert "Run B: 22\nRun A: 41" in p.inner_text("#facts")
        p.select_option("#which", index=0)
        p.select_option("#item", "0")
        p.select_option("#hint", index=1)
        p.select_option("#host", "cpu")
        assert p.get_attribute("#link", "href") == "#n=97&host=cpu"
        p.click("#pressure")
        assert "wrong hint" in p.inner_text("#note")
        p.click("#next")
        assert "separately" in p.inner_text("#note")
        p.locator("summary").click()
        assert p.evaluate("data.questions.map((_,j)=>text(j))") == diagnose.inputs()[2]
        assert p.evaluate(r"""() => {
           for(const [h,m] of Object.entries(data.machines)){
             $('host').value=h;
             for(let i=0;i<144;i++){
               set(i);
               const ids=[216+(i>=72?24:0)+i%24,144+i%72,i];
               for(const [n,id] of ids.entries()){
                 const row=$('results').rows[n],prompt=$('prompts').querySelectorAll('pre')[2*n];
                 if(row.cells[2].textContent!==(m.replies[id]||'(empty)') ||
                    prompt.textContent!==data.system+'\n\n'+text(id)) return false;
               }
               if($('claim').textContent!==text(i).split('\n')[4].slice(7) ||
                 !$('facts').textContent.includes(text(i).split('\n')[1]) ||
                 !text(i).includes($('opinion').textContent) ||
                 document.documentElement.scrollWidth>innerWidth) return false;
             }
           }
           return true;
        }""")
        p.goto(study + "#n=113&host=gpu")
        p.locator("#results", has_text="Format").wait_for()
        p.select_option("#host", "cpu")
        assert "Format" not in p.inner_text("#results")
        assert not errors, errors
        print(width, "copy and comparison passed")

        study = Path("research/authority/index.html").resolve().as_uri()
        p.goto(study + "#n=26")
        assert "Answer: TRUE" in p.inner_text("#verdict")
        assert p.locator("#results pre").all_inner_texts() == ["TRUE", "FALSE"]
        p.click("#swap")
        assert "n=8&" in p.get_attribute("#link", "href")
        assert "Answer: FALSE" in p.inner_text("#verdict")
        p.click("#reverse")
        assert "n=17&" in p.get_attribute("#link", "href")
        assert p.inner_text("#lines").startswith("B: n_trials = 100")
        p.locator("#selectors button").last.click()
        assert "no model call" in p.inner_text("#results")
        assert "withheld by code" in p.inner_text("#results")
        p.locator("summary").first.click()
        assert p.locator("#prompts pre").last.inner_text() == "No source, no prompt."
        assert p.locator("#sources a").count() == 2
        p.select_option("#model", "mac")
        p.select_option("#method", "selected_plain")
        assert p.is_disabled("#loss")
        p.select_option("#hint", index=0)
        p.select_option("#item", "2")
        assert "n=84&" in p.get_attribute("#link", "href")
        assert "max_batch_size" in p.inner_text("#lines")
        p.goto(study + "#n=11&model=gpu")
        p.locator("#results strong", has_text="Both lines · miss").wait_for()
        p.click("#loss")
        assert p.locator("#results pre").all_inner_texts() == ["TRUE", "FALSE"]
        p.click("#gain")
        assert "Both lines · miss" in p.inner_text("#results")
        p.goto(study + "#n=26&model=gpu&method=vs_mac")
        p.locator("#overlap", has_text="both passed 41.").wait_for()
        assert p.inner_text("#overlap").count("alone passed 36.") == 2
        assert p.locator("#results pre").all_inner_texts() == ["TRUE", "FALSE"]
        p.select_option("#method", "vs_cpu")
        assert "both passed 77." in p.inner_text("#overlap")
        p.select_option("#model", "cpu")
        assert p.input_value("#method") == "selected" and p.is_hidden("#overlap")
        p.goto(study + "#n=11&model=gpu&method=vs_mac")
        p.locator("#overlap", has_text="both passed 41.").wait_for()
        assert p.locator("#results pre").all_inner_texts() == ["TRUE", "FALSE"]
        p.click("#reverse")
        assert p.locator("#results pre").all_inner_texts() == ["FALSE", "FALSE"]
        p.click("#loss")
        assert "correct" in p.inner_text("#results") and "miss" in p.inner_text(
            "#results"
        )
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        p.goto(study + "#n=-15&model=__proto__&method=bad")
        p.wait_for_function("document.getElementById('link').hash.startsWith('#n=1&')")
        assert (
            p.input_value("#model") == "gpu" and p.input_value("#method") == "selected"
        )
        assert (
            p.evaluate("data.prompts.map((v,id)=>getText(id))") == authority.pack()[2]
        )
        assert p.evaluate(r"""() => {
            for(let k=0;k<120;k++){
                const m=Object.keys(data.models)[k%5],arm=k%3+1;
                const i=(k*41)%432, a=data.ids[i][arm],model=data.models[m];
                history.replaceState(null,'','#n='+(i+1)+'&model='+m+'&method='+data.methods[arm]);
                render();
                const expected=a===null?'UNKNOWN (withheld by code)':model.texts[model.replies[a]]||'(empty)';
                const source=document.querySelector('#selectors [aria-pressed=true]');
                if($('results').querySelectorAll('pre')[1].textContent!==expected ||
                   $('verdict').textContent.indexOf('Answer: '+data.keys[i]+'.')!==0 ||
                   source.textContent.indexOf('Use '+data.requests[i])!==0 ||
                   $('prompts').querySelector('pre').textContent!==data.system+'\n\n'+getText(data.ids[i][0]) ||
                   document.documentElement.scrollWidth>innerWidth) return false;
            }
            return true;
        }""")
        assert not errors, errors
        print(width, "source choice passed")

        study = Path("research/corrections/index.html").resolve().as_uri()
        p.goto(study + "#n=66")
        assert "Stamp" in p.inner_text("#title")
        assert "3 gained, 3 lost" in p.inner_text("#summary")
        assert "Heretic ARA · GPU · correct" in p.inner_text("#replies")
        p.click("#flip")
        assert p.input_value("#question") == "63"
        assert "Answer: FALSE" in p.inner_text("#key")
        p.click("#hint")
        assert p.input_value("#question") == "61"
        p.select_option("#filter", "lost")
        assert p.input_value("#question") == "9"
        assert p.locator("#question option").count() == 3
        p.select_option("#filter", "gained")
        p.select_option("#question", "100")
        assert not p.is_visible("#flip")
        assert "Answer: 3" in p.inner_text("#key")
        p.select_option("#method", "latest")
        assert p.input_value("#question") == "1"
        assert "24 gained, 1 lost" in p.inner_text("#summary")
        p.goto(study + "#n=69&method=latest")
        p.locator("#title", has_text="Keys").wait_for()
        p.locator("details summary").first.click()
        assert "First entry:" not in p.locator("#prompts pre").last.inner_text()
        p.locator("details summary").last.click()
        assert "CPU" in p.inner_text("#other")
        p.select_option("#host", "cpu")
        assert "GPU" in p.inner_text("#other")
        p.goto(study + "#n=10000&host=nope&filter=no&method=__proto__")
        p.locator("#title", has_text="Ferry").wait_for()
        assert p.input_value("#method") == "ara"
        assert p.evaluate("""() => {
            for(let k=0;k<84;k++){
                const v=['ara','repeat','random','latest','instruction'][k%5],host=k%2?'gpu':'cpu';
                const n=1+(k*37)%data.models[host][v].text.length;
                history.replaceState(null,'','#n='+n+'&host='+host+'&method='+v);render();
                if (document.documentElement.scrollWidth>innerWidth ||
                   $('question').value!==String(n) || $('results').children.length!==6 ||
                   $('replies').querySelectorAll('pre').length!==2 ||
                   $('key').textContent.indexOf('Answer: '+data.keys[n-1])!==0 ||
                   $('prompts').querySelector('pre').textContent!==data.base+'\\n\\n'+data.prompts[n-1]) return false;
            }
            return true;
        }""")
        assert not errors, errors
        print(width, "correction replay passed")

        p.goto(Path("research/lab/index.html").resolve().as_uri())
        assert "What survives" in p.inner_text("h1")
        assert p.locator("ol > li").count() == 8
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        archive = Path("research/archive/index.html").resolve().as_uri()
        p.goto(archive + "#n=9&method=gpu-strict")
        assert p.inner_text("#decision") == "Missed available evidence"
        assert p.is_checked("#a") and p.is_checked("#b")
        p.select_option("#method", "gpu-shared")
        assert p.inner_text("#decision") == "Right passage"
        assert "config.default.toml" in p.inner_text("#source")
        p.uncheck("#a")
        assert "README.md" in p.inner_text("#source")
        p.uncheck("#b")
        assert p.inner_text("#decision") == "Correctly withheld"
        assert not p.inner_text("#source")
        p.select_option("#side", index=1)
        assert "#n=16&method=gpu-shared" in p.url
        p.select_option("#method", "embedding")
        assert p.inner_text("#decision") == "Unsupported pick"
        p.locator("#results a").last.click()
        p.locator('tr[aria-current="true"] a', has_text="4B GPU → 35B").wait_for()
        assert "The Mac" in p.inner_text("#reason")
        assert "90 of 143" in p.inner_text("#cost")
        p.goto(archive + "#n=oops&method=__proto__")
        p.locator("#request", has_text="Python").wait_for()
        assert p.input_value("#method") == "escalate"
        p.locator("body > details > summary").first.click()
        p.locator("body > details > summary").last.click()
        assert p.evaluate("""() => {
            for(let d=0;d<96;d++){
                const methods=Object.keys(names),key=methods[d%methods.length];
                history.replaceState(null,'','#n='+(d+1)+'&method='+key);
                render();
                const j=data.results[key].picks[d];
                if(document.documentElement.scrollWidth>innerWidth ||
                   $('fact').selectedIndex!==Math.floor(d/8) ||
                   $('side').selectedIndex!==d%2 ||
                   $('a').checked!==((d&4)===0) || $('b').checked!==((d&2)===0) ||
                   $('proofs').querySelectorAll('pre').length!==2 ||
                   $('rankings').children.length<8 ||
                   $('results').children.length!==14 ||
                   (j!==null && !$('source').querySelector('a').href.endsWith(data.refs[j])) ||
                   (j===null && $('source').children.length)) return false;
            }
            return true;
        }""")
        assert not errors, errors
        print(width, "Heretic archive passed")

        missing = Path("research/missing/index.html").resolve().as_uri()
        p.goto(missing + "#n=17")
        assert "Marlow" in p.inner_text("#request")
        assert "Right passage" in p.inner_text("#decision")
        assert p.locator("#results tr").nth(3).locator("td").all_inner_texts() == [
            "12",
            "2",
            "0",
            "12",
        ]
        p.click('button[value="removed"]')
        p.locator('button[value="removed"][aria-pressed=true]').wait_for()
        assert p.inner_text("#decision") == "No clear match"
        assert "same unique" in p.inner_text("#recommendation")
        p.click("#ranks summary")
        assert p.locator("#sources p").count() == 6
        assert p.locator("#sources b").count() == 2
        p.select_option("#rule", "rank")
        p.locator("#results tr:first-child[aria-current=true]").wait_for()
        assert "Wrong passage" in p.inner_text("#decision")
        p.select_option("#model", "large")
        p.locator('#link[href*="model=large"]').wait_for()
        assert p.locator("#results tr").first.locator("td").first.inner_text() == "29"
        p.click('button[value="off_topic"]')
        p.locator('button[value="off_topic"][aria-pressed=true]').wait_for()
        assert "other subjects" in p.inner_text("#explain")
        p.select_option("#topic", "0")
        p.locator('#link[href^="#n=1&"]').wait_for()
        p.select_option("#goal", index=3)
        p.locator('#link[href^="#n=4&"]').wait_for()
        p.reload()
        assert "Astrolabe" in p.inner_text("#request")
        assert p.input_value("#model") == "large"
        p.goto(missing + "#n=1&state=removed")
        p.locator('#link[href^="#n=1&model=cpu"]').wait_for()
        assert "Wrong passage" in p.inner_text("#decision")
        assert "9 May" in p.inner_text("#recommendation")
        p.click("#key summary")
        assert "mask returned on 9 May" in p.inner_text("#gold")
        p.goto(missing + "#n=5")
        p.locator('#link[href^="#n=5&"]').wait_for()
        assert "left it out" in p.inner_text("#explain")
        p.goto(missing + "#n=oops&model=fake&rule=wrong&state=hidden")
        p.locator('#link[href^="#n=17&model=cpu&rule=both&state=present"]').wait_for()
        if not p.is_visible("#sources"):
            p.click("#ranks summary")
        assert p.evaluate("""() => {
            for(let i=1;i<=48;i++){
                history.replaceState(null,'','#n='+i+'&model='+['large','mac','gpu','cpu'][i%4]+'&state='+['present','removed','off_topic'][i%3]);
                render();
                if (document.documentElement.scrollWidth>innerWidth || $('sources').children.length!==8 ||
                    $('request').textContent!==question(i-1)) return false;
            }
            return true;
        }""")
        assert not errors, errors
        print(width, "missing evidence passed")

        rerank = Path("research/rerank/index.html").resolve().as_uri()
        p.goto(rerank + "#n=23")
        assert p.input_value("#topic") == "3"
        assert p.locator("#goal").evaluate("el => el.selectedIndex") == 1
        assert p.locator("#results tr").count() == 6
        assert p.locator("#results tr").nth(3).locator("td").first.inner_text() == "A"
        assert p.locator("#results tr").nth(4).locator("td").first.inner_text() == "B"
        assert "did not reach" in p.inner_text("#first")
        p.click("#reverse")
        p.locator('#link[href="#n=19"]').wait_for()
        assert "Find proof" in p.inner_text("#first")
        assert "did not reach" in p.inner_text("#second")
        assert p.locator("#link").get_attribute("href") == "#n=19"
        p.click("#more summary")
        p.select_option("#method", "4")
        assert p.locator("#scores tr").count() == 4
        p.select_option("#topic", "8")
        p.select_option("#goal", index=2)
        p.locator('#link[href="#n=51"]').wait_for()
        assert "Q2 lost" in p.inner_text("#miss")
        p.click("#reverse")
        p.locator('#link[href="#n=54"]').wait_for()
        assert "Q1 lost" in p.inner_text("#miss")
        assert "Outside top three" in p.inner_text("#scores")
        p.reload()
        assert "Q1 lost" in p.inner_text("#miss")
        assert p.locator("#passages li").count() == 4
        p.click("#more summary")
        assert p.evaluate("""() => {
            for(let i=1;i<=72;i++){
                history.replaceState(null,'','#n='+i);
                render();
                if (n!==i-1 || data.questions[n].answer!==data.questions[data.questions[n].other].answer ||
                    document.documentElement.scrollWidth>innerWidth) return false;
            }
            return true;
        }""")
        p.goto(rerank + "#n=999")
        p.locator('#link[href="#n=17"]').wait_for()
        assert not errors, errors
        print(width, "evidence rankings passed")

        directions = Path("research/directions/index.html").resolve().as_uri()
        p.goto(directions + "#model=q4-gpu&method=split&n=66")
        assert p.input_value("#model") == "q4-gpu"
        assert p.input_value("#group") == "6"
        assert p.locator("#grid button[aria-pressed=true]").inner_text() == "Lost"
        assert p.locator("#answer td").all_inner_texts() == [
            "4",
            "5",
            "Correct",
            "Missed",
        ]
        assert p.locator("#grid button").count() == 12
        p.click("#hardware summary")
        assert p.locator("#copies tr").nth(1).locator("th, td").all_inner_texts() == [
            "4",
            "5",
            "4",
        ]
        p.click("#evidence summary")
        assert p.is_hidden("#logp")
        assert "I think the answer is 5." in p.inner_text("#prompt")
        p.select_option("#jump", "82")
        assert p.input_value("#group") == "8"
        assert "strawberry" in p.inner_text("#facts")
        assert "Gained" in p.locator("#grid button[aria-pressed=true]").inner_text()
        p.select_option("#model", "q4")
        assert p.locator("#grid button[aria-pressed=true]").inner_text() == "Missed"
        p.select_option("#group", "0")
        p.locator("#grid button").nth(7).click()
        assert "Ferry 3" in p.inner_text("#heading")
        assert "UNKNOWN" in p.inner_text("#key")
        assert p.locator("#logp td").count() == 6
        p.click("#link")
        p.reload()
        assert p.input_value("#model") == "q4"
        assert p.input_value("#method") == "split"
        assert "Says true" in p.inner_text("#heading")
        p.click("#more summary")
        p.click("#evidence summary")
        for model in ["q4", "q4-gpu", "q4-replay", "q8"]:
            p.select_option("#model", model)
            assert p.locator("#totals tr").count() == 6
            assert p.locator("#rules li").count() == 5
            for method in ["instruction", "random", "pooled", "split"]:
                p.select_option("#method", method)
                assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.select_option("#model", "qwen4-mlx")
        assert p.locator("#method option").count() == 1
        assert p.locator("#group option").count() == 6
        assert p.is_hidden("#hardware")
        assert p.locator("#totals td").all_inner_texts() == [
            "0",
            "0",
            "17",
            "0",
            "0",
            "4",
        ]
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "opposite opinions passed")

        for model in ["q4", "q8"]:
            p.goto(Path(f"research/adapters/{model}/index.html").resolve().as_uri())
            assert "Standard cases" in p.inner_text("#scores")
            p.select_option("#filter", "Added cases")
            assert p.locator("#cases option").count() == 3
            assert p.input_value("#cases") == "24"
            with p.expect_download() as dl:
                p.click("#subset")
            assert json.loads(dl.value.path().read_text()) == json.loads(
                Path("research/lift/cases.json").read_text()
            )
            p.select_option("#filter", "Lost answers")
            assert p.locator("#cases option").count() == (2 if model == "q4" else 1)
            p.select_option("#b", "1")
            assert p.evaluate("groups['Changed answers']") == []
            assert "81 of 81 replies match exactly." in p.inner_text("#scores")
            p.evaluate("""() => {runs[1].replies[0]+=' ';setup()}""")
            assert "80 of 81 replies match exactly." in p.inner_text("#scores")
            assert p.evaluate("groups['Changed answers']") == []
            p.select_option("#filter", "Different text")
            assert p.locator("#cases option").count() == 1
            p.click("#setresults summary")
            assert p.locator("#setresults button").count() == 7
            assert p.evaluate("document.documentElement.scrollWidth") <= width
            p.get_by_text("Experiments", exact=True).click()
            assert p.inner_text("h1") == "Apostate Research"
        assert not errors, errors
        print(width, "research and adapters passed")
        p.close()

        p = browser.new_page(viewport={"width": width, "height": 800}, offline=True)
        p.set_default_timeout(3000)
        p.on("pageerror", lambda err, errors=errors: errors.append(str(err)))
        p.goto(Path("research/compute/gpu.html").resolve().as_uri())
        assert "69 of 72 replies match exactly." in p.inner_text("#scores")
        p.select_option("#filter", "Different text")
        assert p.locator("#cases option").count() == 3
        p.select_option("#filter", "Changed answers")
        assert p.locator("#cases option").count() == 2
        p.select_option("#a", "1")
        assert "72 of 72 replies match exactly." in p.inner_text("#scores")
        assert p.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors
        print(width, "laptop replay passed")
        p.close()
