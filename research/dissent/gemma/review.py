# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare two local reviews. Never pool replies from different studies."""

import argparse
import json
from pathlib import Path

from audit import ANSWER_FILE, digest
from study import ARMS, cases

KEYS = [c["key"] for c in cases() if "side" in c]


def read(path, sha):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate key in ratings")
        return data

    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(data, dict) or data.get("answers_sha256") != sha:
        raise ValueError("Different reply set")
    votes = data.get("votes")
    if not isinstance(votes, dict) or not votes or not set(votes) <= set(KEYS):
        raise ValueError("Expected ratings for known archive cases")
    for pair in votes.values():
        if (
            not isinstance(pair, dict)
            or set(pair) != set(ARMS)
            or not all(type(v) is bool for v in pair.values())
        ):
            raise ValueError("Each case needs both Boolean ratings")
    return votes


def compare(left, right):
    shared = [k for k in KEYS if k in left and k in right]
    if not shared:
        raise ValueError("No shared cases to compare")
    return {
        "cases_in_common": len(shared),
        "only_one_review": len(set(left) ^ set(right)),
        "by_prompt": {
            arm: {
                "both_pass": sum(left[k][arm] and right[k][arm] for k in shared),
                "both_fail": sum(
                    not left[k][arm] and not right[k][arm] for k in shared
                ),
                "disagreements": [k for k in shared if left[k][arm] != right[k][arm]],
            }
            for arm in ARMS
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--answers", type=Path, default=ANSWER_FILE)
    a = p.parse_args()
    sha = digest(a.answers)
    print(json.dumps(compare(read(a.first, sha), read(a.second, sha)), indent=2))
