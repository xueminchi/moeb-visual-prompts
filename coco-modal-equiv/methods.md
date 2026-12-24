# Experimental design and checks

## Setup

[COCOModalEquiv](https://huggingface.co/datasets/mteb/coco-modality-equivalence/tree/8f0d56ee81cb60167d956f2eff75f1a719e4787b) has 120 source IDs in the pinned test split. Each image is associated with a text caption, human speech and synthesized speech. Each of six directions has 120 queries, 120 candidates and one relevant target per query. We used every example, retained matching IDs across modalities and held the full candidate gallery fixed within each direction. The directions share content. We did not pool their queries or combine them with the larger MS COCO text-to-image task.

We evaluated [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b) using the [MTEB wrapper](https://github.com/embeddings-benchmark/mteb/blob/50c192ae19d401061fc396332f4f979d5b65e5bc/mteb/models/model_implementations/google_embeddinggemma.py), with text before media and batch size 12. We directly encoded queries, checked the rendered instructions after tokenization and encoded documents once per direction. Image query embeddings for each condition were identical across all three targets. The reverse tasks shared identical image document embeddings.

We knew the contributor's qualitative results before fixing [our protocol](protocol.json). We wrote three variants of the task sentence and paired each of the four templates across three adjective conditions. We applied each condition only to the query instruction slot.

| Label | Query instruction |
|---|---|
| D | Native wrapper default, `search result` |
| E | Empty slot, original separators retained |
| G1–G4 | Generic caption |
| S1–S4 | Insert “spoken” before “caption” |
| W1–W4 | Insert “written” before “caption” as a second adjective control |

G1 matches the task metadata for text and S1 for speech. Word insertion also changes length. The written control does not establish that the model understands a modality. The [conditions table](results/conditions.csv) gives every instruction verbatim.

## Analysis

We computed exact cosine ranks with descending document ID as the tiebreaker. No tie involved a positive or the tenth-place boundary. With one positive at rank r, nDCG@10 is 1/log₂(1+r) for r up to ten, and zero otherwise. We also checked this against pytrec_eval. Reported scores and changes use a 0–100 scale. The [per-query CSV](results/per_query.csv) stores nDCG as fractions, the ordered top ten, original string IDs, cosine distances from the empty and default conditions, and the positive score minus the best negative score. Read IDs as strings to preserve leading zeros.

We drew 20,000 paired bootstrap samples of the 120 source IDs, using the same indices across conditions and directions. Pointwise percentile intervals condition on the fixed galleries. The primary contrasts are S1 minus G1 for each of three image-query targets, plus each speech contrast minus the text contrast on the same images. We used exact two-sided sign flips on the nonzero paired differences and adjusted the five p-values with Holm's procedure. These tests can give different decisions from unadjusted percentile intervals when few IDs change. Four-template means, ranking changes and reverse directions are descriptive.

The [initial run](evidence/pilot.csv) recorded aggregate nDCG fractions to seven decimals and counts of rank-one hits. A check on processing order prevented saving some per-query outputs in that run. A subsequent disk-capacity error occurred before scoring. After moving the cache and checking order and token multisets separately, we repeated all 84 conditions with the same prompts. All 84 aggregate scores and hit counts matched. Repeating S1 at the original batch size produced identical vectors and top tens. Halving the query batch size retained the same token multiset and positive ranks. The ordered top ten changed on 15 human-speech-to-image and 10 synthetic-speech-to-image queries in that diagnostic. All reported contrasts use batch size 12.

## Rerun the model

The [GPU script](scripts/measure.py) uses the repository’s shared model helpers and dataset downloader. It supports one direction per process. Use Linux with Python 3.12, CUDA, FFmpeg shared libraries, curl and model access. Set CUDA_VISIBLE_DEVICES to the desired GPU before running. From the repository root in a separate environment, run the following commands.

```sh
export BASE="$PWD"
export PYTHONPATH="$BASE${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -r text-audio/requirements-linux.lock
python -m moeb fetch gemma
cd coco-modal-equiv
python ../text-audio/ops/fetch.py coco
mkdir -p runs
export LOG="$(mktemp -d "$PWD/runs/inference.XXXXXXXX")"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for task in i2t i2a_h i2a_s t2i a2i_h a2i_s; do
    python scripts/measure.py "$task" || exit 1
done
python scripts/analyze.py "$LOG" "$LOG"
python scripts/plot.py "$LOG"
python scripts/compact.py "$LOG"
```

Training is unnecessary. The commands save a new run under `runs/`. Different hardware or batch sizes may change near-tied ranks. The archived observations and [CPU replay](README.md#cpu-replay) provide the reference for this analysis.
