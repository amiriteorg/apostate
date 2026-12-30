# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run offline from this directory. No model download needed."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from benchmark import METHODS, decision, grams, score, summary
from encode import encode
from paper import embed, open_search, store
from projection import MODEL, WIDTH, cosine, pack, project, quantize, scan
from train import candidates


def synthetic():
    return {
        "query_mean": torch.zeros(768),
        "document_mean": torch.zeros(768),
        "projection": torch.eye(WIDTH, 768),
    }


def encoder(texts, query):
    v = torch.zeros(len(texts), 768)
    for i, t in enumerate(texts):
        v[i, 0] = 1 if t == "first" else -1
    return v


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.source = self.folder / "passages.txt"
        self.output = self.folder / "vectors.safetensors"
        self.source.write_text("first\nsecond\n")
        self.weights = self.folder / MODEL
        save_file(pack(synthetic()), self.weights)

    def test_signed(self):
        codes, scales = quantize(
            torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0], [100.0, 50.0, -50.0]])
        )
        self.assertEqual(codes.tolist(), [[0, 0, 0], [-127, 0, 127], [127, 64, -64]])
        self.assertTrue(torch.isfinite(scales).all())
        with self.assertRaises(ValueError):
            quantize(torch.tensor([[float("inf")]]))
        self.assertEqual(cosine(codes, codes)[0].tolist(), [0, 0, 0])

    def test_storage_and_cosine(self):
        torch.manual_seed(80)
        v = project(torch.randn(16, 768), pack(synthetic()), False)
        self.assertEqual(v.numel() * v.element_size(), 16 * 256)
        self.assertEqual(v.dtype, torch.int8)
        f = torch.nn.functional.normalize(v.double())
        torch.testing.assert_close(cosine(v, v), f @ f.T)
        idx = [i for _, i in scan(v[:1], v, len(v), 5, block=3)]
        self.assertEqual(idx, (f @ f[0]).argsort(descending=True)[:5].tolist())

    def test_stable_ties(self):
        v = torch.ones(5, WIDTH, dtype=torch.int8)
        self.assertEqual([i for _, i in scan(v[:1], v, 5, 4, block=2)], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            scan(v[:1], v, 5, 0)
        with self.assertRaises(ValueError):
            scan(v[:1], v.float(), 5, 1)

    def test_search_and_file_change(self):
        self.assertEqual(embed(encoder, self.weights, self.source, self.output), 2)
        replay = self.folder / "repeat.safetensors"
        embed(encoder, self.weights, self.source, replay)
        self.assertEqual(self.output.read_bytes(), replay.read_bytes())
        with open_search(self.folder, encoder, self.source, self.output) as find:
            self.assertEqual(find("second", 1), [(1.0, "second")])
            self.assertEqual(find("first", 1), [(1.0, "first")])
            with self.assertRaises(ValueError):
                find(" ")
        with self.assertRaises(ValueError):
            embed(encoder, self.weights, self.source, self.output)
        self.source.write_text("different\nsecond")
        with (
            self.assertRaises(ValueError),
            open_search(self.folder, encoder, self.source, self.output),
        ):
            pass

    def test_wrong_role_or_model(self):
        embed(encoder, self.weights, self.source, self.output, True)
        with (
            self.assertRaises(ValueError),
            open_search(self.folder, encoder, self.source, self.output),
        ):
            pass
        index = self.folder / "docs.safetensors"
        embed(encoder, self.weights, self.source, index)
        changed = pack(synthetic())
        changed["projection"][0, 0] = 0
        save_file(changed, self.folder / "other.safetensors")
        (self.folder / "other.safetensors").replace(self.weights)
        with (
            self.assertRaises(ValueError),
            open_search(self.folder, encoder, self.source, index),
        ):
            pass
        with self.assertRaises(ValueError):
            store(self.output, torch.zeros(2, 128), {})

    def test_triplets(self):
        self.assertEqual(
            grams("Two-WORDS, and_MORE."),
            {("two", "words", "and"), ("words", "and", "more")},
        )
        self.assertEqual(grams("two words"), set())

    def test_ranking(self):
        v = torch.eye(3, 768)
        cases = [
            {"row": 0, "targets": [30, 10]},
            {"row": 1, "targets": [999]},
            {"row": 2, "targets": [30]},
        ]
        head = synthetic()
        result = score(
            v,
            torch.stack([v[0], v[2], v[2]]),
            [10, 20, 30],
            cases,
            (head, pack(head), head),
        )
        for method in METHODS:
            self.assertEqual([c["rank"][method] for c in result], [1, None, 2])
        stats = summary(result)["scores"]
        self.assertEqual(stats["int8"]["mrr"], 0.5)
        self.assertFalse(decision(stats))
        stats["int8"]["top1"] += 1
        self.assertTrue(decision(stats))
        stats["int8"]["top10"] -= 1
        self.assertFalse(decision(stats))

    def test_fit(self):
        torch.manual_seed(65)
        q, d = torch.randn(8, 768), torch.randn(8, 768)
        (_, a), (_, b) = list(candidates(q, d, "prefix", (0, 1)))
        self.assertFalse(torch.equal(a["projection"], b["projection"]))
        self.assertEqual(b["projection"].shape, (256, 768))
        self.assertTrue(torch.equal(q.mean(0), b["query_mean"]))
        self.assertTrue(torch.equal(d.mean(0), b["document_mean"]))

    def test_bad_rows(self):
        self.source.write_text("a\n\nb")
        with self.assertRaises(ValueError):
            embed(encoder, self.weights, self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_resume_after_interruption(self):
        cache = self.folder / "resume"
        texts = ["other"] * 34 + ["first", "a", "b"]
        calls = []

        def record(block, query):
            calls.extend(block)
            if len(calls) > 32:
                raise RuntimeError("interrupted")
            return encoder(block, query)

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                encode(record, texts, False, batch=1, cache=cache)
            self.assertTrue((cache / "0.safetensors").exists())
            calls.clear()
            got = encode(record, texts, False, batch=1, cache=cache)
            self.assertEqual(len(calls), len(texts) - 32)
            self.assertTrue(torch.equal(got, encoder(texts, False)))
            for changed, role in [(texts, True), (["x"] + texts[1:], False)]:
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    encode(record, changed, role, batch=1, cache=cache)
            part = cache / "0.safetensors"
            blob = part.read_bytes()
            part.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                encode(record, texts, False, batch=1, cache=cache)

    def test_manifest(self):
        from verify import load

        path = self.folder / "SHA256SUMS"
        for content in ["", "abc  ../source.txt"]:
            path.write_text(content)
            with self.assertRaises(ValueError):
                load(self.folder)

    def test_related_uses_signed_values_excludes_seed_and_breaks_ties(self):
        import json

        from paper import digest, metadata
        from related import index, nearest

        torch.manual_seed(65)
        vectors = torch.randint(-127, 128, (48, 256), dtype=torch.int8)
        vectors[3] = vectors[2] = vectors[0]
        self.source = self.folder / "titles.jsonl"
        self.source.write_text(
            "".join(json.dumps({"id": i}) + "\n" for i in range(len(vectors)))
        )
        store(
            self.folder / "titles.safetensors",
            vectors,
            metadata(digest(self.source.read_bytes()), "test"),
        )
        titles, values = index(self.folder)
        self.assertEqual(len(titles), len(vectors))
        for seed in range(len(vectors)):
            ref = [
                i
                for _, i in scan(
                    vectors[seed : seed + 1], vectors, len(vectors), len(vectors)
                )
                if i != seed
            ]
            self.assertEqual(nearest(values, seed, 10), ref[:10])
        self.assertEqual(nearest(values, 0, 2), [2, 3])
        self.source.write_text(self.source.read_text().replace("0", "9"))
        with self.assertRaises(ValueError):
            index(self.folder)

    def test_feature_provenance(self):
        from encoders import DENSE
        from paper import digest
        from train import source

        blob = b'{"query":"one"}\n'
        (self.folder / "train.jsonl").write_bytes(blob)
        pin = digest(blob)
        q = torch.ones(1, 768)
        for revision, vectors in [("wrong", q), (DENSE[1], q * torch.nan)]:
            save_file(
                {"queries": vectors, "docs": q.clone()},
                self.folder / "train.safetensors",
                metadata={"base": revision, "source": pin},
            )
            with self.assertRaises(ValueError):
                source(self.folder, "train", pin)
