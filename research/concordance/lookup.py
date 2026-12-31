# SPDX-License-Identifier: AGPL-3.0-or-later
"""An exact name and field lookup for this archive. Runs with the standard library."""

import argparse

from economics import literal

from archive import SOURCE, build, compact, people


def lookup(query, docs, names, without=None):
    if without is not None and (
        type(without) is not int or not 1 <= without <= len(docs)
    ):
        raise ValueError("Unknown note number.")
    index = dict(enumerate(docs, 1))
    index.pop(without, None)
    line = literal(query, index, names)
    if line is None:
        return None
    return {
        "text": index[line],
        "line": line,
        "source": SOURCE + str(names[(line - 1) // 2][0]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query")
    p.add_argument("--without", type=int)
    a = p.parse_args()
    names = people()
    try:
        print(compact(lookup(a.query, build(names)[0], names, a.without)))
    except ValueError as exc:
        p.error(str(exc))
