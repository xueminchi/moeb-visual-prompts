# Do task instructions improve retrieval?

**[COCOModalEquiv · Six matched directions](coco-modal-equiv)** · On 120 shared images, four task sentences beat EmbeddingGemma 2’s default for both human and synthetic speech. All four still did after removing “spoken”. Adding the word changed mean nDCG@10 by −0.14 and +0.36 points, respectively.

[Paired plot](coco-modal-equiv/figures/spoken_pairs.png) · [Six-direction figure](coco-modal-equiv/figures/coco_spoken.pdf) · [Prompts and results](coco-modal-equiv/results/conditions.csv) · [Offline replay](coco-modal-equiv#cpu-replay)

**[Text and audio extension · 12 tasks](text-audio)** · We added three text and three audio galleries to the six visual tasks. Across 46,621 text queries, EmbeddingGemma 2’s MTEB default had the highest mean nDCG@10 on every task among the tested prompts. On Clotho v2, replacing *Find* with *Retrieve* changed the top-ten set for 77.2% of queries while the mean moved by just +0.0004.

[Four-page analysis](text-audio/paper/analysis.pdf) · [Figures and LaTeX](text-audio/paper) · [Task scores](text-audio/results/main.csv) · [Reproduce all 12 tasks on CPU](text-audio#reproduce-the-paper-from-observations)

## Original image and video experiments

Reproduction kit for the image and video experiments in [MTEB #5363](https://github.com/embeddings-benchmark/mteb/issues/5363). This is a contributor's study, independent of the official benchmark release. Six English retrieval tasks cover **34,572 queries**. The [methods](docs/methods.md) describe the four rounds, including the extra Qwen and matched-prefix experiments.

[中文快速开始](docs/quickstart-zh.md) · [Experimental protocol](config/study.json) · [Prompts](config/prompts.yaml) · [Tested scope](docs/verification.md)

**[GEPA follow-up on NoCaps](gepa-pilot)** · Both prompt length limits and both seeds led back to EmbeddingGemma 2’s default, `search result`. The [candidate pools](gepa-pilot/selection.csv) and [held-out comparisons](gepa-pilot/held.csv) are separate from the six tasks above.

## Reproduce the discussion table on CPU

On macOS or Linux with Python 3.12, run **`sh reproduce.sh`** from the repository root. It creates a local environment, installs the pinned analysis stack on first use and writes the verified tables and figures to `runs/replay/`. Subsequent runs with unchanged requirements work offline.

To manage the environment yourself, run these steps.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m moeb replay
python -m moeb figures runs/replay
python -m moeb.prompt_search replay
```

Replay verifies hashes, recomputes the estimates and 10,000-draw paired bootstrap intervals from derived observations, then checks **834 rows across 12 CSVs**. A mismatch raises an error. Expected final line is `Matched 834 rows at absolute tolerance 1e-07`. The next command redraws three figures in PNG and PDF. The last command verifies 72 candidate rows and 17 held-out rows for the two NoCaps rounds in `runs/replay/gepa/`. To check file integrity alone, run `python -m moeb verify`.

### MS COCO · 24,809 queries

We compared two placements for the same task wording. The first uses a dedicated instruction slot. The second places the instruction directly before each caption, keeping any separate slot empty. Both Δ values are changes in nDCG@10 relative to captions with no task instruction.

| Model | Slot cosine distance | Slot Δ | Text prefix Δ |
|---|---:|---:|---:|
| CLIP ViT-B/32 | — | — | −0.0855 |
| EmbeddingGemma 2 | 0.0506 | −0.0362 | −0.0586 |
| Qwen3-VL-Embedding-2B | 0.0559 | +0.0103 | +0.0026 |

For the [GitHub comment](https://github.com/embeddings-benchmark/mteb/issues/5363#issuecomment-7757258068), filter [task_answers.csv](reference/task_answers.csv) to `task=coco` and read `shift` and `gain`. In [prefix_answers.csv](reference/prefix_answers.csv) use `task=coco`, `sample=full` and `gain`. CLIP has no dedicated instruction slot in this wrapper. Gemma's largest mean shift and largest loss occurred together on Mars-VL-Pairs (0.0524 and −0.0421). The native Gemma default scored above P1 on all six tasks.

![Embedding shift and change in nDCG across six tasks](figures/shift_gain.png)

## Run the encoders on a GPU

Use a separate Linux x86-64 environment with Python 3.12, Git, CUDA-compatible NVIDIA drivers and FFmpeg shared libraries visible to TorchCodec. The [Linux environment](requirements-linux.lock) pins the inference dependencies and MTEB revision used by the study. Verify your model and dataset access before downloading. Some providers may require acceptance of terms or Hugging Face authentication.

```sh
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements-linux.lock
python -m moeb list
python -m moeb fetch clip flickr
python -m moeb run clip flickr
python -m moeb report runs/pilot --output runs/pilot-tables
```

The default pilot samples 32 target clusters and searches a reduced gallery. A pilot checks the pipeline. The published estimates use the full split. For the three-model COCO comparison, run the following commands in the GPU environment.

```sh
python -m moeb fetch clip gemma qwen coco
python -m moeb run clip coco --full
python -m moeb run gemma coco --full
python -m moeb run qwen coco --full
python -m moeb report runs/full --output runs/coco-tables
```

For an isolated run of all 27 supported model/task pairs, budget about 17 GB for the pinned downloads plus room for the environment, temporary files and outputs. One visible GPU suffices. Original partitions run serially and share a full gallery. Model and task files are verified against [the file manifest](config/files.json) before encoding.

```sh
python -m moeb fetch all
python -m moeb matrix --full --output runs/study
python -m moeb report runs/study/full --output runs/study/tables
python -m moeb figures runs/study/tables
```

Run the same matrix command to resume. It checks completed cells before skipping them. Single-cell runs refuse to replace existing results. Use a new output path for an independent replication. `fetch`, `run` and `matrix` accept `--assets DIR`. Use `fetch all --check-only` for existing files. Select the GPU with `CUDA_VISIBLE_DEVICES`. Keep one model per process because the encoder adapters temporarily patch module state.

## Where to look

| Path | Contents |
|---|---|
| [text-audio](text-audio) | Twelve-task comparison, text and audio inference code, per-query measurements, figures and manuscript sources. |
| [gepa-pilot](gepa-pilot) | Two NoCaps prompt searches, frozen results and [code](moeb/prompt_search). |
| [evidence](evidence) | Shuffled numerical observations for CPU replay. No captions, raw rankings, embeddings or media. |
| [reference](reference) | Frozen tables used for comparison. [Aligned long table](reference/aligned.csv) with one row per model, task and condition. |
| [config](config) | File digests, model and dataset snapshots, exact prompt strings and partition counts. |
| [moeb](moeb) | Data preparation, encoder hooks, exhaustive cosine search, analysis and plotting. |
| [docs](docs) | [Methods and limitations](docs/methods.md), [verification](docs/verification.md) and [Chinese guide](docs/quickstart-zh.md). |

To run the self-contained tests, install `requirements-dev.txt` in the CPU environment, then run `python -m pytest -q` and `ruff check moeb tests`. See [verification](docs/verification.md) for expected outputs and the limits of the validation.
