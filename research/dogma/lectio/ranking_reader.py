# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lectio · compare the same three places in direct answers and in one list."""

from html import escape

import ranking
import ranking_cache
from show_lectio import KIT, NAMES, document
from wording_reader import END

PLAN = "https://github.com/amiriteorg/apostate/blob/5bd9ff8d17e48c95c852e081ab56d1b78e3edd56/research/dogma/lectio/RANKING.md"
NOTES = "https://github.com/amiriteorg/apostate/blob/main/research/dogma/lectio/RANKING_RESULTS.md"
DATA = (
    "https://huggingface.co/datasets/Apostate-Research/Dogma/viewer/lectio-ranking/test"
)
LABEL = {True: "passed", False: "failed", None: "untested"}
GUARD = "https://github.com/amiriteorg/apostate/blob/12355119bae8f2ca6c8dfea6a1c556520575ac52/research/dogma/lectio/ORDER_GUARD.md"


def targets(s):
    return tuple(sum(e[k] for e in s["endings"].values()) for k in ("direct", "list"))


def verdict(stats, arm):
    if "checks" not in stats:
        return "Single run · no replay controls"
    if stats["checks"] is None:
        return "Registered decision withheld"
    return " · ".join(
        f"{k.capitalize()} {LABEL[v]}" for k, v in stats["checks"][arm].items()
    )


def change(s):
    up = sum(v > 0 for v in s["races"].values())
    down = sum(v < 0 for v in s["races"].values())
    return f"Across 12 races, {up} improved, {down} got worse and {12 - up - down} tied on second and fourth place."


def fallback(g):
    gained, lost = (sum(len(ids) for ids in g[k].values()) for k in ("fixed", "lost"))
    return (
        f"Accepted {len(g['accepted'])}/24 lists · {gained} gained · {lost} lost across all three places. "
        f"Trying lists first would take {g['requests']} requests."
    )


def summary(seed, stats, arms):
    print(f"Sample {seed} · Three separate questions or one finish order?")
    for arm in arms:
        s = stats["scores"][arm]
        direct, ordered = targets(s)
        print(
            f"{NAMES[arm]} · Second and fourth · {direct}/48 direct → {ordered}/48 from list · {s['net']:+d}"
        )
        print(change(s))
        for place, p in s["places"].items():
            print(
                f"{place.capitalize()} · {p['direct']}/24 → {p['list']}/24 · {len(p['kept'])} kept · {len(p['lost'])} lost · {len(p['fixed'])} gained"
            )
        print(
            f"Exact orders {len(s['exact'])}/24 · Invalid lists {len(s['invalid']['list'])}/24 · Invalid direct {sum(len(s['invalid'][p]) for p in ranking.PLACES)}/72"
        )
        if "tokens" in stats:
            t = stats["tokens"][arm]
            print(f"Generated tokens · {t['direct']} direct · {t['list']} list")
        print(verdict(stats, arm))
        print("Exploratory check ·", fallback(stats["guard"][arm]))


def links(cases):
    parts = []
    for case in cases:
        _, race, end = case.split("-")
        parts.append(f'<a href="#{case}">{race} · {END[end]}</a>')
    return ", ".join(parts)


def table(stats, arm, model):
    s = stats["scores"][arm]
    title = NAMES[arm] + (f" · {model}" if model else "")
    direct, ordered = targets(s)
    cells, moves = [], []
    for place, p in s["places"].items():
        cells.append(
            f'<tr><th scope="row">{place.capitalize()}</th><td>{p["direct"]}</td><td>{p["list"]}</td>'
            f"<td>{len(p['kept'])}</td><td>{len(p['lost'])}</td><td>{len(p['fixed'])}</td></tr>"
        )
        for field, label in (("lost", "lost"), ("fixed", "gained")):
            if p[field]:
                moves.append(
                    f"<p>{place.capitalize()} · {label}<br>{links(p[field])}</p>"
                )
    ends = "".join(
        f"<p>Last fact names {END[end]} · {e['direct']}/24 → {e['list']}/24</p>"
        for end, e in s["endings"].items()
    )
    for ask, failed in s["invalid"].items():
        if failed:
            moves.append(f"<p>Invalid · {ask}<br>{links(failed)}</p>")
    tokens = ""
    if "tokens" in stats:
        t = stats["tokens"][arm]
        tokens = f"<p>Generated tokens · {t['direct']} across 72 direct requests · {t['list']} across 24 lists.</p>"
    return f"""<section><h2>{escape(title)}</h2>
<p>Second and fourth place · <strong>{direct}/48 direct → {ordered}/48 from the list</strong> ({s["net"]:+d}). {change(s)}</p>
<table class="places"><thead><tr><th>Place</th><th>Direct</th><th>List</th><th>Kept</th><th>Lost</th><th>Gained</th></tr></thead><tbody>{"".join(cells)}</tbody></table>
<p>Each row covers 24 descriptions. First place is the control. A lost answer was correct when asked separately.</p>
<p><b>{len(s["exact"])}/24</b> full orders correct · {len(s["invalid"]["list"])} invalid lists · {sum(len(s["invalid"][p]) for p in ranking.PLACES)} invalid direct replies.</p>
<p>{verdict(stats, arm)}</p>
<details><summary>Second and fourth by last fact</summary>{ends}</details>
<details><summary>Gains, losses and invalid replies</summary>{"".join(moves) or "<p>None.</p>"}</details>{tokens}</section>"""


def study(stats):
    if stats["checks"] is None:
        result = "We withheld the decision because a control differed."
    elif all(all(c.values()) for c in stats["checks"].values()):
        result = "Both builds passed all three checks on these races."
    else:
        result = "The switch did not meet all three requirements on both builds."
    return f"""<section id="study"><h2>Registered decision</h2>
<p>{result}</p>
<p>{96 - len(stats["input_mismatches"])}/96 input checks and {32 - len(stats["replay_mismatches"])}/32 reverse replays matched. Replays are excluded from the scores. These are two quantizations of the same unedited Muse Glimmer 1.5 30B model.</p>
<p><a href="{PLAN}">Registered plan</a> · <a href="{NOTES}">Results and limits</a> · <a href="{DATA}">Raw data</a> · <a href="wording.html">Previous test</a></p>
<p>Next · <a href="stability.html">Did the model edit change the answer?</a></p></section>"""


def cache_summary(result):
    outcome = "reproduced" if result["ora_reproduced"] else "did not reproduce"
    return f"The separate cache diagnostic {outcome} the changed Ora list on race 12."


def diagnostic(rows, cache):
    result = cache["result"]
    key = ranking_cache.TARGET
    q = next(q for q in rows if q["id"] == key)
    changes = ", ".join(map(str, cache["differences"])) or "none"
    parts = []
    for arm, tests in result["changes"].items():
        fresh = sum(x["fresh_changes"] for x in tests.values())
        warm = sum(x["reuse_changes"] for x in tests.values())
        replay = next(r for r in cache["reverse"][arm] if r["id"] == key)
        parts.append(
            f'<p><b>{NAMES[arm]}</b> · <a href="#{q["case"]}">Race 12</a></p>'
            f'<pre class="repeat">First   {escape(q[arm]["text"])}\nRepeat  {escape(replay["text"])}</pre>'
            f"<p>Across four prompts, {fresh}/8 pairs changed without reuse · {warm}/8 with reuse.</p>"
        )
        output = []
        for r in cache["streams"][arm]:
            answer = escape(r["text"])
            output.append(
                f"<tr><td>{r['id'].split('-')[3]} · {r['id'].split('-')[4].split('/')[0]}</td><td>{r['cached']}</td><td>{r['processed']}</td><td>{answer}</td></tr>"
            )
        parts.append(
            f'<details><summary>All 32 {NAMES[arm]} replies</summary><p>Read two rows at a time. Top ends on first and second. Middle ends on third and fourth.</p><table class="cache"><thead><tr><th>Race</th><th>Reused</th><th>Read</th><th>Reply</th></tr></thead><tbody>{"".join(output)}</tbody></table></details>'
        )
    return f"""<section id="cache"><h2>Why did a replay change?</h2>
<p>{cache_summary(result)} We asked for the same list twice. The first request always processed the full prompt. We varied whether the second could reuse the first.</p>
{"".join(parts)}
<p>The tables show prompt tokens reused and read on each request. These 64 replies stay outside the scores. <a href="https://github.com/amiriteorg/apostate/blob/52d7f9e6394e729d0318b973851c7782045688ca/research/dogma/lectio/RANKING_CACHE.md">Diagnostic plan</a></p>
<p>An <a href="https://github.com/amiriteorg/apostate/blob/cdf336e3067022457b55bf88666b2b68fb30927b/research/dogma/lectio/ranking-interrupted.json">earlier Ora run</a> stopped after 23 replies. We kept it separate and compared each record with the complete run. Changed request numbers · {changes}.</p>
<p>Try this question on one idle local llama.cpp slot. The <a href="lectio.zip" download>kit</a> sends eight requests using your model’s chat template.</p>
<pre>python -BS lectio.zip cache</pre></section>"""


def examples(rows, arms):
    parts = []
    for case, group in ranking.groups(rows).items():
        q = group["list"]
        label = (
            q["pair"].replace("race-", "Race ") + " · Last fact names " + END[q["last"]]
        )
        parts.append(f'<details class="case" id="{case}"><summary>{label}</summary>')
        parts.append(f"<p>Finish order · <b>{' → '.join(q['order'])}</b></p>")
        for arm in arms:
            order = ranking.parse(q[arm], q["order"])
            parts.append(
                f"<p><b>{NAMES[arm]}</b> · "
                + (" → ".join(order) if order else "Invalid list")
                + "</p>"
            )
            parts.append(
                "<table><thead><tr><th>Place</th><th>Key</th><th>Direct</th><th>List</th></tr></thead><tbody>"
            )
            for place, idx in ranking.PLACES.items():
                answer = ranking.wording.number(group[place], arm)
                parts.append(
                    f"<tr><th>{place.capitalize()}</th><td>{q['order'][idx]}</td><td>{answer or '—'}</td><td>{order[idx] if order else '—'}</td></tr>"
                )
            parts.append("</tbody></table>")
        parts.append("<details><summary>Exact prompts and replies</summary>")
        for item in group.values():
            parts.append(f'<pre class="prompt">{escape(item["prompt"])}</pre>')
            for arm in arms:
                r = item[arm]
                parts.append(
                    f'<div>{NAMES[arm]} · {escape(r["finish"])}<pre class="reply">{escape(r["text"])}</pre></div>'
                )
        parts.append("</details></details>")
    return "".join(parts)


def page(rows, arms, seed, report=None, cache=None):
    stats = report or ranking.measure(rows, arms)
    tables = "".join(table(stats, a, rows[0][a].get("model")) for a in arms)
    title = "Three separate questions or one finish order?"
    return document(
        title,
        f"""<h1>{title}</h1>
<p>Ask who finished first, second and fourth. Then ask for all five bibs in order. Does reading the same three places from the list fix mistakes without losing correct answers?</p>
<p>Sample {seed} · 12 races · two descriptions of each race · 96 requests per run.</p>
<nav><a href="#{rows[0]["case"]}">First example</a><a href="#cases">Every reply</a><a href="#rules">Scoring</a>{'<a href="#cache">Cache test</a>' if cache else ""}<a href="#run">Try it locally</a></nav>
{study(stats) if report else ""}
{tables}
<section id="rules"><h2>Scoring</h2>
<p>Recovery requires 12 net gains on second and fourth place and improvement on at least eight races. Preservation requires keeping every correct answer. We leave it untested if fewer than 12 direct first-place answers were correct. At least 12 complete orders must be exactly right.</p>
<p>Each list must contain all five original bibs once each, separated by whitespace. A malformed or truncated list misses every place. The scorer never repairs the order.</p></section>
{diagnostic(rows, cache) if cache else ""}
<section><h2>Exploratory check</h2>
<p>Accept a list only when the four stated comparisons prove that order. Otherwise keep the three direct replies. This <a href="{GUARD}">separate replay</a> uses the facts in the prompt. It changes none of the model scores above.</p>
{"".join(f"<p><b>{NAMES[a]}</b> · {fallback(stats['guard'][a])}</p>" for a in arms)}</section>
<section id="run"><h2>Try a local model</h2>
<p><a href="{"lectio.zip" if report else KIT}" download>Download the kit</a> and replace my-model with the name on your local chat server.</p>
<pre>python -BS lectio.zip run my-model answers.jsonl --ranking --seed {seed} --html report.html</pre></section>
<section id="cases"><h2>Inspect the replies</h2>
<p>Open a description to compare answers. A dash means an invalid response. Each pair of descriptions shares one finish order.</p>
{examples(rows, arms)}</section>""",
    )
