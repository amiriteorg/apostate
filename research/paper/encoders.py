# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local text encoders. Load data and safetensors only, with no Hub code execution."""

import hashlib
import json
import os
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_TELEMETRY="1"
)
import torch
import torch.nn.functional as F
import transformers as t
from safetensors.torch import load_file

DENSE = ("google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e")
SPARSE = (
    "opensearch-project/opensearch-neural-sparse-encoding-asym-multilingual-v1",
    "78d58ddbbe5978106f3aa4708471e1bc2fe1d851",
)


def check_base(folder, name):
    manifest = Path(__file__).with_name("base-hashes")
    for line in manifest.read_text().splitlines():
        expected, path = line.split("  ", 1)
        if path.rsplit("/", 1)[0] == name:
            with (folder / Path(path).name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(
                        f"Different encoder file {path}. Use the pinned revision."
                    )


def dense(folder):
    folder = Path(folder)
    check_base(folder, "gemma")
    tok = t.AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model = t.AutoModel.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, dtype=torch.float32
    ).eval()

    @torch.inference_mode()
    def encode(texts, query):
        prefix = "task: search result | query: " if query else "title: none | text: "
        batch = tok(
            [prefix + x for x in texts],
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        if batch.input_ids.shape[1] > 512:
            raise ValueError(
                "Split long documents into shorter passages (512 tokens including the prefix)."
            )
        states = model(**batch).last_hidden_state
        return F.normalize((states * batch.attention_mask.unsqueeze(2)).sum(1), dim=1)

    return encode


def sparse(folder, query):
    """Use the native GTE document and ModernBERT query backbones and the local MILCO weights."""
    folder = Path(folder)
    if query:
        folder = folder / "query_0_MLMTransformer"
    check_base(folder, "sparse/query_0_MLMTransformer" if query else "sparse")
    tok = t.PreTrainedTokenizerFast(
        tokenizer_file=str(folder / "tokenizer.json"),
        pad_token=json.loads((folder / "tokenizer_config.json").read_bytes())[
            "pad_token"
        ],
    )
    config = json.loads((folder / "config.json").read_bytes())
    state = load_file(folder / "model.safetensors")
    bb = {k[8:]: state.pop(k) for k in list(state) if k.startswith("m_model.")}
    if query:
        model_class = t.ModernBertModel
        cfg = t.ModernBertConfig.from_dict(config["backbone_config"])
    else:
        model_class = t.GteModel
        cfg = t.GteConfig()
    model, info = model_class.from_pretrained(
        None, config=cfg, state_dict=bb, output_loading_info=True, dtype=torch.float32
    )
    if any(info.values()) or config["token_k"] != 16 or config["prune_alpha"] != 0:
        raise ValueError("Unexpected OpenSearch checkpoint.")
    model.eval()

    def layer(x, key):
        return F.linear(x, state[key + ".weight"], state.get(key + ".bias"))

    @torch.inference_mode()
    def encode(texts):
        batch = tok(
            texts, padding=True, return_tensors="pt", return_token_type_ids=False
        )
        if batch.input_ids.shape[1] > 512:
            raise ValueError("Split passages longer than 512 tokens.")
        h = model(**batch).last_hidden_state
        if query:
            h = layer(h, "projector.lift")
            h = h + layer(F.gelu(layer(h, "projector.fc1")), "projector.fc2")
        else:
            h = layer(h, "projector")
        prefix = "mlm_head.predictions."
        h = F.gelu(layer(F.gelu(h), prefix + "transform.dense"))
        norm = prefix + "transform.LayerNorm."
        h = F.layer_norm(
            h,
            (768,),
            state[norm + "weight"],
            state[norm + "bias"],
            eps=config["layer_norm_eps"],
        )
        logits = layer(h, prefix + "decoder")
        values, indices = logits.topk(config["token_k"])
        kept = logits.zero_().scatter_(2, indices, values)
        return torch.log1p(
            torch.relu((kept * batch.attention_mask.unsqueeze(2)).amax(1))
        )

    return encode
