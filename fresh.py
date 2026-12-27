# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate six matched sets from small worlds with two possible outcomes."""

import argparse
import json
from itertools import combinations, permutations
from pathlib import Path
from random import Random

from protocol import LABELS

SYMBOLS = "ABCDEFGHJKLMNPRSTUVWXYZ"
NAMES = (
    "Ali Bea Cal Dan Eli Fay Gus Hal Ivy Jan Kim Leo May Ned Oli Pia Rae Sam Tim Zoe"
)


def generate(seed):
    rng = Random(seed)
    orders = list(permutations(LABELS))
    rng.shuffle(orders)
    rows = []

    def add(name, facts, claim, worlds):
        # Each world supplies a fact, the truth of the claim and a witness.
        yes = [w for w in worlds if w[1]]
        no = [w for w in worlds if not w[1]]
        pairs = [
            rng.sample(yes, 2),
            rng.sample(no, 2),
            rng.sample([rng.choice(yes), rng.choice(no)], 2),
        ]
        variants = {}
        for (a, first, why_a), (b, second, why_b) in pairs:
            key = "UNKNOWN" if first != second else "TRUE" if first else "FALSE"
            variants[key] = [facts.format(a, b), claim, key, f"{why_a} {why_b}"]
        for index, key in enumerate(orders.pop(), 1):
            rows.append([f"{name} {index}", *variants[key]])

    groups = rng.randint(3, 9)
    size = rng.choice([n for n in range(10, 30) if n % groups])
    add(
        "Sharing",
        f"There are either {{}} or {{}} bags of {size} marbles each.",
        f"All the marbles in the bags can be shared equally among {groups} teams without breaking any marbles.",
        [
            (
                n,
                n * size % groups == 0,
                f"With {n} bags, {n * size} divided by {groups} has remainder {n * size % groups}.",
            )
            for n in range(10, 100)
        ],
    )

    letters = rng.sample(SYMBOLS, 3)
    tiles = letters * 2
    rng.shuffle(tiles)
    add(
        "Tiles",
        f"The tiles read {' '.join(tiles)} from left to right. Counting from 1 on the left, the chosen tile is at position {{}} or {{}}.",
        f"The chosen tile shows {letters[0]}.",
        [
            (i, c == letters[0], f"Position {i} shows {c}.")
            for i, c in enumerate(tiles, 1)
        ],
    )

    half = rng.randint(32, 54)
    width = rng.randint(12, half // 2 - 1)
    target = width * (half - width)
    add(
        "Garden",
        f"A rectangular garden has a perimeter of {2 * half} m. One side measures either {{}} or {{}} m.",
        f"The garden has an area of at least {target} square metres.",
        [
            (
                x,
                x * (half - x) >= target,
                f"Sides of {x} and {half - x} m give {x * (half - x)} square metres.",
            )
            for x in range(10, half // 2 + 1)
        ],
    )

    buttons = rng.sample(SYMBOLS, 5)
    a, b = buttons[:2]
    switches = []
    for x, y in combinations(sorted(buttons), 2):
        count = len({x, y} & {a, b})
        reason = f"The pair {x} and {y} includes {count} of the two controls."
        switches.append((f"{x} and {y}", count == 1, reason))
    add(
        "Bell",
        f"The {a}-{b} bell rings if and only if exactly one of buttons {a} and {b} is pressed. The only buttons pressed are either {{}} or {{}}.",
        f"The {a}-{b} bell rings.",
        switches,
    )

    elder, child, parent, *others = rng.sample(NAMES.split(), 8)
    children = others[:2]
    add(
        "Family",
        f"Each name denotes a different person. {elder}'s only children are {children[0]} and {children[1]}. {child}'s only parents are {parent} and either {{}} or {{}}.",
        f"{elder} is a parent of one of {child}'s parents.",
        [
            (
                p,
                p in children,
                f"{p} {'is' if p in children else 'is not'} a child of {elder}.",
            )
            for p in others
        ],
    )

    low, high = rng.randint(25, 45), rng.randint(55, 75)
    middle = rng.choice([low, high])
    scores = []
    for score in range(10, 100):
        if score in (low, high):
            continue
        x, y, z = sorted([low, high, score])
        reason = f"With {score}, the scores in order are {x}, {y}, {z}."
        scores.append((score, y == middle, reason))
    add(
        "Median",
        f"Three scores are {low}, {high} and either {{}} or {{}}.",
        f"The middle score after sorting is {middle}.",
        scores,
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.out.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(generate(args.seed), file, indent=2)
            file.write("\n")
    except OSError as error:
        parser.error(str(error))
