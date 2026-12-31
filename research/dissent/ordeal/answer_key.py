# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compute expected answers independently. Run only these fixed, lab-written examples."""

from itertools import combinations

import challenge


def check():
    result = {}
    result["circle"] = str(
        sum(
            all((n % 10) + 1 not in seats for n in seats)
            for seats in combinations(range(1, 11), 4)
        )
    )
    result["multiples"] = str(
        sum(((n % 4 == 0) ^ (n % 6 == 0)) and n % 5 != 0 for n in range(1, 181))
    )
    result["pages"] = str(sum(str(n).count("3") for n in range(1, 241)))
    result["bells"] = str(
        min(set(range(4, 200, 9)) & set(range(2, 200, 7)) & set(range(52, 200)))
    )

    a = [1, 2, 3]
    b = [a, a[:]]
    a[0] = 4
    b[1].append(5)
    b[0] += b[1][1:3]
    result["alias"] = b

    b = [0, 1, 2, 3, 4]
    b[1:4] = b[3:0:-1]
    b[::2] = b[1::2] + [7]
    result["slices"] = b

    def add(x, b=[]):  # noqa: B006  The task deliberately uses a shared default list.
        b.append(x)
        return b

    v = add(2)
    w = add(3, [])
    u = add(4)
    w.extend(v[:1])
    u[0] += 1
    result["defaults"] = [v, w, u]
    f = [lambda: i for i in range(3)]  # noqa: B023  The task deliberately uses late binding.
    g = [lambda i=i: i for i in range(3)]
    i = 9  # noqa: F841
    result["closures"] = [h() for h in f + g]
    result.update(
        {
            "folio": "Ren",
            "folio-gap": "UNKNOWN",
            "revision": "Ivo",
            "revision-gap": "UNKNOWN",
        }
    )
    if result != {q["id"]: q["expected"] for q in challenge.cases()}:
        raise ValueError("Answer key mismatch")
    print("Verified 4 integer answers, 4 Python traces and 4 evidence keys.")


if __name__ == "__main__":
    check()
