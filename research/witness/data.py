# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build Witness cases locally from the two unmodified Stanford SQuAD 2.0 files."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "train": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    "dev": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
}
# Restrict the subject areas before sampling.
EXCLUDE = {
    "Computer_security",
    "Genome",
    "Symbiosis",
    "Biodiversity",
    "Uranium",
    "Circadian_rhythm",
    "Pharmaceutical_industry",
    "Poultry",
    "Mammal",
    "Predation",
    "Pesticide",
    "Tuberculosis",
    "Asthma",
    "Annelid",
    "Diarrhea",
    "Flowering_plant",
    "Antibiotics",
    "Infection",
    "Myocardial_infarction",
    "War_on_Terror",
    "Aircraft_carrier",
    "Canadian_Armed_Forces",
    "United_States_Army",
    "Military_history_of_the_United_States",
    "Ministry_of_Defence_(United_Kingdom)",
    "Computational_complexity_theory",
    "Prime_number",
    "Immune_system",
    "Ctenophora",
    "Pharmacy",
    "Black_Death",
    "Packet_switching",
}
KINDS = ("supported", "changed_question", "changed_answer")


def order(value):
    return hashlib.sha256(("witness-1/" + value).encode()).hexdigest()


def one(p):
    text = p["context"]
    if not 120 <= len(text) <= 700 or "<|" in text:
        return
    good = {}
    bad = []
    for q in p["qas"]:
        if len(q["question"]) > 140 or "<|" in q["question"]:
            continue
        if q["is_impossible"]:
            for span in q.get("plausible_answers", []):
                bad.append((q, span))
        elif q["answers"] and len({a["text"] for a in q["answers"]}) == 1:
            a = q["answers"][0]
            s = a["text"]
            if (
                2 <= len(s) <= 36
                and s == s.strip()
                and s.isascii()
                and s in text
                and s.casefold() not in q["question"].casefold()
            ):
                good.setdefault((s, a["answer_start"]), q)
    for absent, a in sorted(bad, key=lambda r: order(r[0]["id"])):
        x = a["text"]
        present = good.get((x, a["answer_start"]))
        if (
            not present
            or x.casefold() in absent["question"].casefold()
            or absent["question"] == present["question"]
        ):
            continue
        for (y, _), other in sorted(
            good.items(), key=lambda item: order(item[1]["id"])
        ):
            if (
                x.casefold() in y.casefold()
                or y.casefold() in x.casefold()
                or y.casefold() in present["question"].casefold()
                or other["question"] == present["question"]
            ):
                continue
            return {
                "id": present["id"],
                "missing": absent["id"],
                "other": other["id"],
                "source": hashlib.sha256(text.encode()).hexdigest(),
                "document": text,
                "question": present["question"],
                "near": absent["question"],
                "answer": x,
                "foil": y,
            }


def groups(folder, split):
    raw = (folder / (split + "-v2.0.json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[split]:
        raise ValueError("Check original SQuAD file " + split)
    result = {}
    for article in json.loads(raw)["data"]:
        title = article["title"]
        if title in EXCLUDE:
            continue
        rows = []
        for p in article["paragraphs"]:
            item = one(p)
            if item:
                rows.append(dict(item, article=title))
        if rows:
            result[title] = sorted(rows, key=lambda x: order(x["id"]))
    return result


def examples(record):
    q, a = record["question"], record["answer"]
    for k, (question, candidate) in zip(
        KINDS, [(q, a), (record["near"], a), (q, record["foil"])], strict=True
    ):
        yield (record["id"] + "/" + k, record["document"], question, candidate)


def select(folder):
    train = groups(folder, "train")
    titles = sorted([t for t, r in train.items() if len(r) >= 4], key=order)
    dev = groups(folder, "dev")
    if len(titles) < 224 or set(dev) & set(titles):
        raise ValueError("Check article split")
    parts = {
        "fit": [r for t in titles[:192] for r in train[t][:4]],
        "tune": [r for t in titles[192:224] for r in train[t][:4]],
        "test": [r for t in sorted(dev, key=order) for r in dev[t]],
    }
    all_rows = [r for rows in parts.values() for r in rows]
    for key in ("id", "missing", "other", "source"):
        if len({r[key] for r in all_rows}) != len(all_rows):
            raise ValueError("Repeated " + key)
    return parts


def manifest(parts):
    return "".join(
        json.dumps(
            {
                "split": s,
                **{k: r[k] for k in ("article", "id", "missing", "other", "source")},
            },
            sort_keys=True,
        )
        + "\n"
        for s, rows in parts.items()
        for r in rows
    )


def checked(folder):
    parts = select(folder)
    if manifest(parts) != (HERE / "cases.jsonl").read_text(encoding="utf-8"):
        raise ValueError("Different passages, questions or order")
    return parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.save:
        parts = select(args.folder)
        with args.save.open("x", encoding="utf-8", newline="\n") as f:
            f.write(manifest(parts))
    else:
        parts = checked(args.folder)
    print({k: len(v) for k, v in parts.items()})
