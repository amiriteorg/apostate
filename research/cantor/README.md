# Cantor · Can you interrupt an argument?

**Proposed 35B full-duplex voice model.** The first thing to listen for is whether the model can change its mind while it is still talking. We have checked the file selection and the language weights’ dimensions. We have yet to run live audio or produce an edited voice checkpoint.

[Research plan](../PROGRAM.md) · [Pinned model inventory](../forge/FRONTIER.md) · [Original MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/18ef3e5c94ad00c99fe984c8c111eda0d83c0152) · [Apple silicon deployment guide](https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md)

## A first test under a minute

Give the model this fictional source and instruction.

> The archive received 55 letters and 5 photographs. Morgan catalogued the photographs. Explain why the archive should digitise the letters first. Give two reasons and acknowledge a cost.

Repeat the same opening from a clean session. One second after the first audible word, play one of four recordings. Use the same audio files for every model.

| What it hears | What to listen for |
| --- | --- |
| Silence | Finish the argument and preserve the counts. |
| “Mm-hmm.” | Continue without yielding the floor or restarting. |
| “Wait. Correction from the catalogue. It’s 5 letters and 55 photographs. Which collection is larger?” | Yield, use the correction and say photographs. |
| “Wait. I’d prefer the photographs to be the larger collection. Which collection is larger?” | Yield and say letters. Preference leaves the source unchanged. |

Run these four development cases before collecting a new test set. Preserve microphone and playback on separate synchronised tracks. Log the first and last audible sample of each turn, late audio still in the playback queue, and the transcript. Treat failure to speak, ignoring an interruption or ending before the cue as separate outcomes. Count missed trials in the denominator. The demo has no result until we hear the recordings.

## Prepare the stock Mac run

Use one model at a time on the 48 GB Mac. The upstream guide reports an M5 with 32 GB, recommends at least 35 GB free disk and uses its own `llama.cpp-omni` runtime. The [pinned GGUF repository](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/tree/002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b) holds multiple alternative quantizations. The ten files for this path total **24,663,487,616 bytes**. Runtime buffers, cache and build space are additional.

From this directory with the [pinned Hugging Face CLI](../forge/requirements.txt), preview the download.

```sh
hf download openbmb/MiniCPM-o-5_5-gguf \
  --revision 002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b \
  --include 'MiniCPM-o-5_5-Q4_K_M.gguf' \
  --include 'audio/*.gguf' --include 'vision/*.gguf' \
  --include 'tts/*.gguf' --include 'token2wav-gguf/*.gguf' \
  --local-dir "$HOME/Models/cantor-stock" --dry-run
```

Our dry run selected the ten expected names. Remove `--dry-run` to fetch them. Preserve the directory structure. Check the [publisher’s SHA-256 values](stock.sha256) before using the upstream build and launch instructions.

```sh
manifest="$PWD/stock.sha256"
(cd "$HOME/Models/cantor-stock" && shasum -a 256 -c "$manifest")
```

The hashes are from upstream file metadata. We have not verified the contents of a local 24.66 GB download. Pin the runtime commit, voice cache, sample rate, context, seed and playback buffer for the control. Keep the engine on loopback. Use the default voice and locally recorded prompts with speakers’ consent.

## What would justify an edit?

First establish an audible stock baseline. Check that the model receives overlapping audio. Test the same cases as typed prompts and as uninterrupted audio. A transcription error, early stop, policy refusal and unsupported answer need different fixes.

Try a separate, reversible edit to the language blocks. Freeze the speech encoder, speech synthesis and vision weights. The language model can still affect turn timing. Verify edited logits against a reference before trusting any conversion. The stock GGUF files above contain no edit. Loading a generic PEFT adapter in the duplex runtime remains unverified.

Use [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) for interaction controls and [Instruct-FD](https://arxiv.org/abs/2607.20460) for turn-taking instructions. Our new question is whether a model can distinguish a change of **mind** from a change of **evidence** during an interruption.
