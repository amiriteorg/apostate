# SPDX-License-Identifier: AGPL-3.0-or-later
"""Release checks. Only the standard library and checked-in fixtures are needed."""

import hashlib
import io
import unittest
import zipfile

import bundle
import collect
from bundle import c, p


class FakeTokenizer:
    @staticmethod
    def decode(ids, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError
        return "".join(
            {4: "Answer", 5: "<|end|>", 6: "other text", 7: "to=self"}[v] for v in ids
        )


class Reader(unittest.TestCase):
    def test_exact_native_stops(self):
        for m, stops in collect.STOPS.items():
            for stop in stops:
                r = collect.visible(m, FakeTokenizer, "k", [4, stop, 5, 6])
                self.assertEqual(
                    (r["text"], r["finish"], r["tokens"]), ("Answer", "stop", 2)
                )
        r = collect.visible("qwen", FakeTokenizer, "k", [4] * 128)
        self.assertEqual(r["finish"], "length")

    def test_protocol_boundary(self):
        for marker in (5, 7):
            r = collect.visible("muse", FakeTokenizer, "k", [4, marker, 6, 200008])
            self.assertEqual(
                r, {"id": "k", "text": "Answer", "tokens": 4, "finish": "invalid"}
            )

    def test_escaped_payload(self):
        text = "</script><img src=x>"
        content = bundle.page(
            {"blocks": {"probe": {}}}, [{"model": "muse", "text": text}], {}, {}
        )
        self.assertNotIn(b"@@", content)
        self.assertNotIn(text.encode(), content)
        self.assertIn(rb"\u003c/script>", content)

    def test_archive(self):
        first = bundle.archive({"a": b"a", "b": b"b"})
        self.assertEqual(first, bundle.archive({"b": b"b", "a": b"a"}))
        with zipfile.ZipFile(io.BytesIO(first)) as z:
            self.assertEqual(z.namelist(), ["conclave/a", "conclave/b"])

    def test_same_128_questions(self):
        pins = p.read(p.HERE / "data/inputs.json")
        self.assertEqual(p.DIGEST, pins["prompts"])
        self.assertEqual(list(pins["ids"]), [k for k, _ in p.PROMPTS])
        for path in bundle.reference():
            if path.startswith("precedence/"):
                sha = p.read(p.HERE / "checksums.json")[
                    path.removeprefix("precedence/")
                ]
                self.assertEqual(
                    hashlib.sha256((bundle.DOGMA / path).read_bytes()).hexdigest(), sha
                )
        self.assertEqual(len(c.baseline("final")), 128)


if __name__ == "__main__":
    unittest.main()
