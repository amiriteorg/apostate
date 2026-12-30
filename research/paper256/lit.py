# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read just the author questions and nonempty titles of LitSearch."""

from pathlib import Path

import pyarrow.parquet as pq

REVISION = "9573fb284a1026c998df47024b888a163f0f0e25"


def documents(folder):
    files = sorted((Path(folder) / "corpus_clean").glob("*.parquet"))
    rows = pq.read_table(files, columns=["corpusid", "title"]).to_pylist()
    return sorted(
        (r["corpusid"], " ".join(r["title"].split())[:192])
        for r in rows
        if r["title"].strip()
    )


def questions(folder):
    files = sorted((Path(folder) / "query").glob("*.parquet"))
    return [
        (i, r["query"], r["corpusids"], r["query_set"])
        for i, r in enumerate(pq.read_table(files).to_pylist())
        if r["query_set"] in ("manual_iclr", "manual_acl")
    ]
