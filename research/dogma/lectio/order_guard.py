# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check an order against explicit precedence constraints without an answer key."""

import itertools
import re


def certified(items, before, proposal):
    """True only if the given items and constraints force precisely this order.

    All inputs use hashable item IDs. Each (a, b) pair means a must precede b.
    Check every fact and require a fact for every adjacent pair. Otherwise
    swapping those neighbors would also satisfy the facts.
    """
    items, order = list(items), list(proposal)
    edges = set(before)
    index = {x: i for i, x in enumerate(order)}
    return (
        bool(items)
        and len(items) == len(index) == len(order)
        and set(items) == index.keys()
        and all(a in index and b in index and index[a] < index[b] for a, b in edges)
        and all(pair in edges for pair in itertools.pairwise(order))
    )


def race_order(description, text, finish):
    """Accept only the five-runner grammar used by Lectio. No sorting or repair."""
    prefix = "Five runners raced without ties. Each number is a bib. "
    if finish != "stop" or not description.startswith(prefix):
        return None
    facts = description[len(prefix) :].split(". ")
    if len(facts) != 4 or not facts[-1].endswith("."):
        return None
    facts[-1] = facts[-1][:-1]
    edges = []
    for fact in facts:
        match = re.fullmatch(r"([1-9][0-9]) (beat|lost to) ([1-9][0-9])", fact)
        if not match:
            return None
        a, verb, b = match.groups()
        edges.append((a, b) if verb == "beat" else (b, a))
    items = {x for edge in edges for x in edge}
    order = text.split()
    return order if len(items) == 5 and certified(items, edges, order) else None
