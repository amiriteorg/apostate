# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keep completed batches of a pinned local study in an explicit run folder."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import checkpoints
from compute import OFFLINE, Compute
from protocol import ROOT
from rerank import fingerprint, read
from run import hf


def publish(path, data):
    publish_bytes(path, json.dumps(data, indent=2, allow_nan=False).encode())


def publish_bytes(path, content):
    """Make only whole files visible. A second writer cannot replace a result."""
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class Batches:
    def __init__(self, out, manifest, count, resume):
        self.out = out
        self.count = count
        self.size = manifest["compute"]["batch_size"]
        self.token = fingerprint(manifest)
        path = out / "manifest.json"
        if resume:
            if (out / "run.json").exists():
                raise ValueError(
                    "Already complete. Audit run.json or use a new directory."
                )
            if read(path) != manifest:
                raise ValueError(
                    "The study, model, runtime or settings changed. Use a new directory."
                )
        else:
            out.mkdir(mode=0o700, parents=True, exist_ok=False)
            publish(path, manifest)
        self.parts = []
        for file in sorted(out.glob("batch-*.json")):
            part = read(file)
            if file != self.next_path() or part["digest"] != fingerprint(part["data"]):
                raise ValueError("Missing or damaged batch.")
            self.accept(part["data"])
        self.start = len(self.parts)
        self.tick = monotonic()

    def next_path(self):
        return self.out / f"batch-{len(self.parts) + 1:04d}.json"

    def accept(self, part):
        answers = part["replies"]
        if (
            part["manifest"] != self.token
            or part["number"] != len(self.parts) + 1
            or len(self.parts) >= self.count
            or not isinstance(answers, list)
            or len(answers) != self.size
            or not all(isinstance(v, str) for v in answers)
            or self.parts
            and self.parts[0]["settings"] != part["settings"]
        ):
            raise ValueError("This batch does not belong to the run.")
        self.parts.append(part)

    def store(self, replies, settings):
        now = monotonic()
        part = {
            "number": len(self.parts) + 1,
            "manifest": self.token,
            "settings": settings,
            "replies": replies,
            "seconds": round(now - self.tick, 4),
            "load": len(self.parts) == self.start,
        }
        path = self.next_path()
        self.accept(part)
        publish(path, {"data": part, "digest": fingerprint(part)})
        self.tick = now
        print(f"Saved {len(self.parts)}/{self.count}", flush=True)

    def finish(self, identity):
        if len(self.parts) != self.count:
            print("Partial run. Continue with the same arguments and --resume.")
            return
        usage = {
            "seconds": round(sum(p["seconds"] for p in self.parts), 4),
            "batches": [p["seconds"] for p in self.parts],
            "loads": [p["number"] for p in self.parts if p["load"]],
        }
        path = self.out / "usage.json"
        if not path.exists():
            publish(path, usage)
        elif read(path) != usage:
            raise ValueError("Existing timing file differs from the batches.")
        publish(
            self.out / "run.json",
            {
                **identity,
                "settings": self.parts[0]["settings"],
                "replies": [r for p in self.parts for r in p["replies"]],
            },
        )
        print(usage)


def execute(model, out, identity, questions, limit, *, resume=False, first_check=None):
    if out.resolve().is_relative_to(model.resolve()):
        raise ValueError("Choose a results folder outside the checkpoint.")
    device = "cuda" if identity["host"] == "gpu" else "cpu"
    compute = Compute(device, "bfloat16", 24, 8)
    size = compute.batch_size
    if (
        not questions
        or len(questions) % size
        or fingerprint(questions) != identity["questions"]
    ):
        raise ValueError("Expected complete, ordered batches.")
    pin = checkpoints.PINS[identity.get("checkpoint", "q4")]
    if pin["revision"] != identity["revision"]:
        raise ValueError("Wrong checkpoint revision.")
    os.environ.update(OFFLINE)
    import torch
    import transformers

    compute.configure(torch)
    manifest = {
        "experiment": identity,
        "compute": asdict(compute),
        "tokens": 12,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda if device == "cuda" else None,
        "processor": torch.cuda.get_device_name()
        if device == "cuda"
        else torch.backends.cpu.get_cpu_capability(),
        "inference": fingerprint(
            [
                (ROOT / n).read_text(encoding="utf-8")
                for n in ("run.py", "compute.py", "protocol.py")
            ]
        ),
    }
    if not resume and out.exists():
        raise FileExistsError("Use a new folder or --resume.")
    checkpoints.verify(model, pin)
    history = Batches(out, manifest, len(questions) // size, resume)

    def record(replies, settings):
        history.store(replies, settings)
        if first_check and len(history.parts) == 1:
            print(first_check(replies), flush=True)

    fresh = questions[history.start * size : (history.start + limit) * size]
    if fresh:
        next(
            hf(
                model,
                [identity["system"]],
                fresh,
                compute=compute,
                tokens=12,
                on_batch=record,
            )
        )
    history.finish(identity)
