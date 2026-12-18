# Prompt sensitivity across four retrieval targets

[Short summary](issue-brief.md) · [Analysis PDF](paper/analysis.pdf) · [English text](paper/English-analysis.md) · [Scores](results/main.csv) · [Code](scripts) · [MTEB #5363](https://github.com/embeddings-benchmark/mteb/issues/5363)

Three text and three audio retrieval tasks extend the [six visual tasks](../README.md). We evaluated EmbeddingGemma 2 on 46,621 English text queries with fixed galleries. These are independent contributor experiments.

- On each of the 12 tasks, the MTEB default had a higher mean nDCG@10 than all four sentence prompts tested. Of the 48 paired sentence-minus-default comparisons, 37 had Bonferroni-adjusted intervals entirely below zero.
- On Clotho v2, replacing *Find* with *Retrieve* changed the top-ten set for 4,033 of 5,225 queries (77.2%). Mean nDCG@10 moved from 0.0996 to 0.1000. The first result changed for 18.2% of queries.
- Three separate audio-to-text diagnostics use 2,321 audio queries derived from the same data. The twelve-task result covers only text queries.

![Embedding shift and score changes for the primary sentence versus an empty slot, and ranking changes after replacing one verb](paper/shift_and_ranking.png)

## Use in a manuscript

- [Results](paper/section.tex) and [methods](paper/methods.tex) can be included separately. The full [LaTeX document](paper/analysis.tex) includes captions and supplementary analyses. The figures use embedded type and are supplied as PDF, editable SVG and PNG.
- [Baseline comparison](paper/instruction_effects.pdf) and [rank sensitivity](paper/shift_and_ranking.pdf) show one point per task and condition. There is no pooled average.
- [Main table](results/main.csv), [individual arms](results/conditions.csv), [paraphrases](results/wording.csv), [adjusted intervals](results/familywise.csv), [model controls](results/models.csv), [audio Hit@5](results/audio_hit5.csv), [reverse audio](results/audio_query.csv), [ArguAna sensitivity](results/arguana_sensitivity.csv) and [AudioCaps sensitivity](results/audiocaps_sensitivity.csv) are machine-readable. Numeric scores, rates and differences in CSV files are fractions. The paper multiplies scores and differences by 100. Cosine distances and Jaccard remain on their original scale.

## Reproduce the paper from observations

Start at the repository root with Python 3.12 on Linux or macOS. Keep the full checkout because the visual comparison uses the original [observations](../evidence) and [task metadata](../reference/main.csv). The score calculations need no network access after installation. Tectonic is optional and uses its own TeX cache to build the PDF.

~~~sh
cd text-audio
python -m pip install -r requirements.txt
sh scripts/replay.sh
~~~

Each run writes to a fresh directory under `text-audio/runs/` and leaves the supplied tables and figures untouched. The replay recalculates all nine CSV tables, regenerates the plots and LaTeX tabulars and checks numerical assertions. It includes 10,000 paired bootstrap draws per task and 100,000 draws for the separate sensitivity analysis. The latter uses two-sided percentile cutoffs 0.025/48 and 1−0.025/48 for the 48 sentence-minus-default contrasts. There are no adjusted claims for the remaining endpoints. Seed 5363 is reset per task. All inference is exploratory. PDF metadata and rendering can vary across machines.

## Conditions and scope

D is the native task-specific MTEB default. P0 leaves the instruction field empty within the same template. P1 is the primary sentence. P2 changes one retrieval verb and P3–P4 are further paraphrases. [Text and audio prompts](prompts.json) give the task ID followed by P1 through P4. [Visual prompts](../config/prompts.yaml) include additional legacy arms outside the main comparison. [Reverse prompts](reverse.json) were written for the diagnostic. The initial design and prompt checksums are in frozen.sha256. Later checks include the reverse direction, linked caption groups and the 48-comparison adjustment.

In main.csv, delta = P1 − P0, vs_default = P1 − D, shift = 1 − cosine(P1,P0), changed compares membership under P2 and P1, and range covers P1–P4 task means. In models.csv the reference condition is explicit. Jina changes are query-side adapter or prefix interventions. CLIP and CLAP metadata edits leave model inputs unchanged. A literal prefix changes text. Visual Gemma prefix rank statistics against P0 are blank because the original archive used P1 as the rank reference. Re-encoding P1 reproduced the ordered top ten on all six newly evaluated tasks. AudioCaps provides two query configurations with identical ordered IDs and texts. NFCorpus uses the published relevance grades. Identical IDs are excluded on ArguAna. The five unreachable queries remain in the main denominator. All paired intervals condition on the fixed gallery.

## Provenance and inference

- The previous [visual study](https://github.com/xueminchi/moeb-visual-prompts/tree/f9608558609dca1ce123e8050ec645433c358295) supplied the six visual observation sets and the shared loader and encoding utilities. Its [study.json](../config/study.json) records the original MTEB revision and model IDs. The new tasks use the [MTEB wrappers and definitions](https://github.com/embeddings-benchmark/mteb/tree/50c192ae19d401061fc396332f4f979d5b65e5bc) with local, revision-pinned test data. The audio tasks are AudioCaps and v2 of Clotho and MACS. HF file revisions and hashes are in snapshots/. Values and repeat-check metadata are in evidence/. The repository excludes media, query texts, model weights and original per-query IDs.
- The primary artifact is the offline replay above. For separate GPU inference, ops/data.py reads verified source files under full/. The source retrieval script is ops/fetch.py and expects Python 3.12, curl, pinned manifests and network access. The GPU entry points ops/run.py and ops/reverse.py depend on the original visual study's moeb package, licensed model access where required, the GPU libraries recorded in each run JSON, the MTEB checkout and an audio-capable TorchCodec installation. Set BASE to the parent of the original study's verified assets directory and LOG to an empty output directory. Use one process per GPU. No GPU is needed to read or reproduce the reported numbers.
- A forward cell takes a model key (gemma, nano, small or clap) and a task key (sci, nf, arg, au, clo or mac). CLAP runs on audio only. Each reverse job takes a task key, zero-based partition index and partition count. The original runs used two partitions for au, three for clo and one for mac. The reverse evaluation deduplicates exact caption strings, unions their positive edges and checks that every partition used an identical caption gallery. It is a matched diagnostic, separate from official reverse task scores.

### Optional GPU inference

Use a separate Linux environment with Python 3.12, CUDA and FFmpeg shared libraries. Start at the repository root. The extension uses the visual study’s dependency versions with a newer MTEB revision. The following example runs one text-to-audio cell. The download commands require network access and model permissions.

~~~sh
export BASE="$PWD"
export PYTHONPATH="$BASE${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -r text-audio/requirements-linux.lock
python -m moeb fetch gemma
cd text-audio
python ops/fetch.py clo
mkdir -p runs
export LOG="$(mktemp -d "$PWD/runs/inference.XXXXXXXX")"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
python ops/run.py gemma clo
~~~

To run the other cells, fetch the remaining datasets and CLAP with `python ops/fetch.py sci nf arg au mac clap` before switching to offline mode. Fetch both Jina models with `python -m moeb fetch nano small` from the repository root. Run `python ops/run.py MODEL TASK` for each pair described above. An example reverse partition is `python ops/reverse.py clo 0 3`. The audit and AudioCaps grouping scripts are [audit.py](ops/audit.py) and [dependence.py](ops/dependence.py). Inference writes to `$LOG`. CPU replay uses the published observations in `evidence/`.
