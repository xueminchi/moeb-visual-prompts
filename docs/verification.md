# Verification record

## Offline

Tested with CPython 3.12 using a fresh analysis environment. `python -m moeb replay` verifies SHA-256 checksums before it processes any numerical data. It recomputes 12 tables, compares their schemas and row keys, matches strings exactly and compares numeric fields at absolute tolerance 1e−7. The reference run matched all 834 rows, including the 126 long-format rows and 300 interval rows. Rows in different output files can describe the same comparison.

The three PNG plots matched the originals byte for byte in the tested environment. Font rendering and PDF metadata can vary. `python -m pytest -q` covers prompt rendering, multi-positive scoring, ties, order vs. membership, cluster weights, paired filtering, checksums, corrupted inputs and the values quoted on GitHub. The low-draw test for point estimates is separate from the default full bootstrap replay.

## Encoder path

Verified on existing Linux CUDA environments with the original pinned assets. Each test ran in a clean process using this repository's data loader, encoding adapters, ranking and output validation. The environment used MTEB 2.28.6 at the locked revision, PyTorch 2.10.0, Sentence Transformers 6.3.0 and Transformers 5.27.1.

| Mode | Model | Dataset | Queries |
|---|---|---|---:|
| Full | CLIP ViT-B/32 | Flickr30k | 5,000 |
| Pilot | CLIP ViT-B/32 | MS COCO | 160 |
| Pilot | EmbeddingGemma 2 | MS COCO | 160 |
| Pilot | EmbeddingGemma 2 | Mars-VL-Pairs | 32 |
| Pilot | Qwen3-VL-Embedding-2B | MS COCO | 160 |
| Pilot | Qwen3-VL-Embedding-2B | VATEX v2 | 32 |
| Pilot | Jina Omni Nano | MSVD | 32 |
| Pilot | Jina Omni Small | MSR-VTT | 32 |

The Flickr30k full run reproduced CLIP mean nDCG@10 of 0.73679528 and the literal-prefix result of 0.71047086. All emitted per-query numerical fields matched the original audit after applying its row permutation. The download path was also tested separately from an empty asset directory on Flickr30k.

The pilot gallery contains only selected targets. Its scores are unsuitable for comparison to a full result. The complete 27-cell GPU matrix was originally run in four rounds. The packaging check reran the eight entries above. The GPU tests reused the installed environment and cached assets. A clean installation of the Linux environment and fresh downloads of every model were not repeated. Use the pinned requirements, platform-appropriate video libraries and the pilot command to check a new machine.

## NoCaps follow-up

The [GEPA replay](../gepa-pilot) checks both frozen selections and rebuilds the held-out scores, Top-10 set change rates and 10,000-draw paired intervals. It reads the stored search and dev means. The two CSVs have 72 candidate rows and 17 held-out rows including repeated selections. On the original data, the portable loader recovered all four group hashes from the pinned parquet files and the published indices.

With `gepa==0.1.4` installed alongside the test dependencies, two additional CPU tests use the real optimizer with synthetic scores and scripted proposals. The original experiments used GPU workers. We tested the portable single-GPU driver with these substitutes and verified its asset loader separately. A fresh end-to-end GPU search with this driver remains untested.
