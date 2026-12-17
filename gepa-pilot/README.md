# Can GEPA improve on `search result`?

**All four searches kept EmbeddingGemma 2’s default.** On a custom NoCaps text-to-image task, we ran GEPA with two seeds under each of two length limits. The hand-written prompt pools also selected `search result`. In the short-label round we tested the strongest non-default choice from each pool on fresh images. All three scored lower than the default.

[All candidates](selection.csv) · [Held-out scores](held.csv) · [Search code](../moeb/prompt_search/search.py) · [Question in MTEB #5363](https://github.com/embeddings-benchmark/mteb/issues/5363#issuecomment-7800270000)

## Held-out nDCG@10

Each round used a **different** set of 1,024 images and 5,120 captions. Compare scores within a round. The default and all selectors picked identical text, so they share one evaluation per round. Each row below represents one distinct input.

| Round | Prompt | How chosen | nDCG@10 | Δ vs. default [95% CI] |
|---|---|---|---:|---:|
| 1–12 words | `search result` | Default and all winners | 0.90125 | — |
| | Empty task slot | Control | 0.88522 | −0.01603 [−0.01923, −0.01291] |
| | Find an image that matches the given caption. | Sentence control | 0.89426 | −0.00699 [−0.00984, −0.00423] |
| 1–3 words | `search result` | Default and all winners | 0.90772 | — |
| | `image retrieval` | Best non-default, hand-written | 0.90303 | −0.00469 [−0.00695, −0.00245] |
| | `source image` | Best non-default, GEPA 5363 | 0.88907 | −0.01865 [−0.02247, −0.01492] |
| | `search material` | Best non-default, GEPA 15363 | 0.90254 | −0.00518 [−0.00749, −0.00290] |

“Best” means highest **development** score within a pool. We locked the short-label alternatives before scoring the second holdout. The first round generated 22 proposals of 6–12 words, which motivated the tighter limit. The follow-up generated 15 two-word and seven three-word proposals. These runs cover one encoder, one proposer, one retrieval setup and a small search budget. They leave open whether GEPA helps on other tasks or at larger budgets.

## Reproduce the tables on CPU

From the repository root, use Python 3.12 with the [analysis dependencies](../requirements.txt).

```sh
python -m pip install -r requirements.txt
python -m moeb.prompt_search replay
```

After installation this works offline. It checks file hashes, repeats prompt selection from saved search and development means, verifies both frozen lists and recomputes scores and paired intervals from the observations. Expect `Matched 72 candidate rows and 17 held-out rows`. Output goes to `runs/replay/gepa/`. The 17 rows keep all selector names, including those that chose the same text.

## What was searched?

- **Encoder.** We froze [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b). Only the task field in `task: TASK | query: CAPTION` changed. We used the MTEB Flickr30k interface for template metadata. All images and captions came from [NoCaps validation](https://huggingface.co/datasets/mm-eval/NoCaps/tree/90a15f935505429318e46a172deb514b45c0cee9). The [encoder](../moeb/prompt_search/encoder.py) reuses image embeddings, keys query scores by prompt within a split and checks the actual token inputs.
- **Search.** Each seed (5363 and 15363) started from the default and added 11 distinct suggestions from [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). GEPA 0.1.4 used 768 search examples for feedback in batches of 32 and 256 for internal selection. The proposer saw four hard and two easy examples with ranks, margins to the tenth image and scores. The [fixed pools](../moeb/prompt_search/__init__.py) each had 12 entries including the default. We matched pool size and retrieval scoring coverage. GEPA also incurred generation costs.
- **Selection.** Both rounds shared the search images (one caption per image) and a separate development split (two captions per image). Each split contained 1,024 images. Each pool’s highest development mean won, breaking ties by pool order with the default first. This comparison includes proposals rejected by GEPA’s internal step. We also saved GEPA’s own winners. Both procedures agreed in all four runs. Only the [frozen first-round](pilot/freeze.json) and [second-round](short/freeze.json) prompts reached their respective holdouts.
- **Scoring.** Each caption has one relevant image. We ranked the full split by cosine similarity, with nDCG@10 equal to `1/log2(1+rank)` through rank ten and zero thereafter. We resampled image groups with all five captions together, using identical draws across prompts (10,000 draws, seed 5363). The percentile intervals condition on the gallery and selected prompts. They omit search variability and multiple-comparison corrections. Top-10 change counts queries where set membership changed, ignoring order.

## Evidence and data boundaries

[Indices](indices.npz) contain four disjoint arrays named `search`, `dev`, `pilot` and `short`. Each row gives the zero-based image row in the concatenated [parquet shards](nocaps.json) and five indices into that image’s caption list. The [loader](../moeb/prompt_search/data.py) verifies each original group digest, including caption order and image hashes. We screened IDs, byte hashes, perceptual hashes (64-bit dHash, distance ≤4) and normalized captions, including checks against the earlier study’s 8,247 still images and 34,572 queries. Near duplicates and pretraining overlap remain possible. We did not compare individual frames of the earlier videos.

The [pilot](pilot) and [short](short) folders contain per-seed proposals, internal decisions, aggregate scores, frozen inputs and reports. Each `paired.npz` array has 1,024 rows × 5 captions, in split order. Each `changed.npz` records a Boolean Top-10 change for the same observations. Raw media, captions, model weights and full retrieval lists are excluded. These are custom retrieval results, independent of the official NoCaps captioning evaluation and MTEB leaderboard.

## Run a new search on one GPU

Use the [Linux GPU environment](../README.md#run-the-encoders-on-a-gpu) with access to both models and the dataset. Install the extra GEPA dependency in a fresh environment. Select one available CUDA device for each command.

```sh
python3.12 -m venv .venv-gepa
source .venv-gepa/bin/activate
python -m pip install -r requirements-gepa.txt
python -m moeb.prompt_search fetch
CUDA_VISIBLE_DEVICES=0 python -m moeb.prompt_search run pilot
CUDA_VISIBLE_DEVICES=0 python -m moeb.prompt_search run short
```

`fetch` stores and checks pinned assets under `assets/`. Use `fetch --check-only` for existing files. The [driver](../moeb/prompt_search/run.py) runs both seeds serially and writes a new directory per round under `runs/gepa/`. Use `--output PATH` for another run. The original experiments parallelized independent workers. Sampling and floating-point differences may change the proposals. Use CPU replay for exact published comparisons. See the [verification record](../docs/verification.md#nocaps-follow-up) for tested scope.
