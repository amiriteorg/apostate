# SPDX-License-Identifier: AGPL-3.0-or-later
"""One explicit local compute configuration for inference, editing and replay."""

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# Transformers can otherwise fetch CUDA kernels even for a local checkpoint.
OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "USE_HUB_KERNELS": "NO",
}


@dataclass(frozen=True)
class Compute:
    device: str = "cpu"
    dtype: str = "float32"
    batch_size: int = 6
    threads: int = 6

    def __post_init__(self):
        if self.device not in ("cpu", "cuda") or self.dtype not in (
            "float32",
            "bfloat16",
        ):
            raise ValueError("Choose cpu or cuda and float32 or bfloat16.")
        if self.batch_size < 1 or self.threads < 1:
            raise ValueError("Batch size and CPU threads must be positive.")

    @staticmethod
    def arguments(parser):
        group = parser.add_argument_group("Local Transformers compute")
        group.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        group.add_argument(
            "--dtype", choices=["float32", "bfloat16"], default="float32"
        )
        group.add_argument("--batch-size", type=int, default=6)
        group.add_argument("--threads", type=int, default=6)

    @classmethod
    def parse(cls, args):
        return cls(args.device, args.dtype, args.batch_size, args.threads)

    def flags(self):
        return [
            v
            for k, value in asdict(self).items()
            for v in ("--" + k.replace("_", "-"), str(value))
        ]

    def configure(self, torch):
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise ValueError(
                    "CUDA requested but unavailable. Choose --device cpu or install a GPU build of PyTorch on a compatible host."
                )
            if self.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise ValueError(
                    "This GPU does not support bfloat16. Try --dtype float32."
                )
        torch.set_num_threads(self.threads)
        return getattr(torch, self.dtype)


DEFAULT = Compute()


def usage_argument(parser):
    parser.add_argument(
        "--usage",
        type=Path,
        help="Write elapsed time and peak memory counters to a new JSON file",
    )


def record_usage(file, start, compute):
    if file is None:
        return
    data = {"seconds": round(time.monotonic() - start, 3), **asdict(compute)}
    if sys.platform.startswith("linux"):
        import resource

        data["peak_rss_bytes"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
    if compute.device == "cuda":
        import torch

        data["gpu"] = torch.cuda.get_device_name()
        data["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    with file.open("x") as f:
        json.dump(data, f, indent=2)
