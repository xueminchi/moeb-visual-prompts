# Methods and data notes

The [issue](https://github.com/embeddings-benchmark/mteb/issues/5363) asks whether using a task instruction moves query embeddings, changes retrieval quality and makes rankings sensitive to wording. The visual subset uses the [proposed measures](https://github.com/embeddings-benchmark/mteb/issues/5363#issuecomment-7744236093) with [model-specific query hooks](https://github.com/embeddings-benchmark/mteb/issues/5363#issuecomment-7748697709). Qwen, punctuation and the literal text prefix are local extensions. Text-only, audio and COCOModalEquiv results belong to a separate contribution.

## Design

| MTEB task | Queries | Gallery | Bootstrap unit |
|---|---:|---:|---|
| Flickr30kT2IRetrieval | 5,000 | 1,000 | Target image |
| MSCOCOT2IRetrieval | 24,809 | 5,000 | Connected component of images sharing positive labels |
| MarsVLPairsT2IRetrieval | 2,247 | 2,247 | Target image |
| VATEXT2VRetrieval.v2 | 977 | 977 | Source video |
| MSRVTTT2V | 879 | 879 | Video row |
| MSVDT2VRetrieval | 660 | 660 | Video row |

The first round used Flickr30k and VATEX. Four tasks followed. We then evaluated a second free-text model and extra wordings and ran a separate prefix control. The first-verb contrast was selected after the initial Gemma runs. Treat it and the follow-up diagnostics as exploratory.

[study.json](../config/study.json) identifies the upstream [MTEB commit](https://github.com/embeddings-benchmark/mteb/tree/2e81bd717a2cfb77d0bd4ad577954bcf49c24887), task source files, model revisions and test splits. File checks use SHA-256 for large-file objects and the Git blob SHA-1 for ordinary files. A temporary private Hub cache resolves nested model loads to the same revision. Only the verified files are linked into that cache. The video wrappers use their own frame sampling with audio disabled. Gemma uses up to 56 frames at 1 fps, Qwen uses 4–64 at 1 fps, and Jina uses 32. Seven trailing-frame decode warnings occurred per MSVD pass. All 660 clips remained.

## Query conditions

* **D** invokes the native wrapper. **P0** retains the template with an empty instruction. **P1** is the task wording. **P2** changes the first verb. **P3–P4** are two more rewrites. **P5–P8** vary the verb or politeness. **G** is Qwen's generic instruction. The 126 condition rows include the six Qwen D/P1 aliases. Exact wording is in [prompts.yaml](../config/prompts.yaml).
* [Query hooks](../moeb/retrieval.py) override Gemma's task table and fallback or Qwen's resolved instruction. They check the unpadded tokens for the intended instruction and caption, including duplicate captions. Identical Qwen D and P1 tokens are expected. Repeat P1 and require the ordered top ten to match. The period test drops the final period after instruction resolution to avoid automatic punctuation.
* CLIP uses metadata-only changes as a negative control. The literal-prefix experiment appends one space to P1 and puts it before the original caption. Dedicated slots remain empty. The same 15 potentially truncated queries are excluded for every model in the restricted comparison (one Flickr30k and 14 Mars). All 32,056 queries remain in the full analysis.
* Jina Omni Nano and Small vary the retrieval or text-matching adapter and the presence of the Query prefix in a two-by-two design. Documents always use the original retrieval path. Nano aliases image and video placeholders. For homogeneous inputs only, the adapter suppresses the unused placeholder during validation, restoring it before actual processing.

## Scoring and uncertainty

A fixed visual gallery is shared across all query conditions in each model-task run. Every query searches all documents by cosine similarity. Ties use descending document ID as a string. The [ranker](../moeb/retrieval.py) checks binary nDCG@10 against pytrec_eval. All labeled positives enter ideal DCG, including 126 multi-positive COCO queries. For consistency Mars uses nDCG@10 here, although the original task prioritizes MRR.

Distances use one minus cosine similarity for the same query. The primary gain is P1 minus P0. The P1–P4 spread uses the largest minus the smallest of the four mean scores. Query-level top-ten replacement requires at least one different member. A pure reorder counts as zero replacements. For L replacements, Jaccard is (10 − L)/(10 + L). The fixed-hit subset has at least one labeled hit and the same set of hit positions. Unlabeled items may be relevant.

Intervals are percentile bounds on 10,000 paired cluster draws with NumPy PCG64 seed 5363. Resampling uses the same cluster draws for all variants of a task. Estimates weight queries equally. Intervals condition on the gallery and have no multiplicity adjustment. Cross-model distances reflect different embedding spaces. The data cannot isolate instruction training as a cause. Changing batching alone initially altered some Gemma video lists. We repeated VATEX and MSR-VTT using the original partitions and reproduced the baseline ranks. The repository preserves those boundaries.

## Numerical files

[Evidence](../evidence) stores one compressed NumPy file per model-task pair. Each array is one-dimensional. Rows are jointly shuffled across models within each task. The cluster code retains resampling membership. Each arm records nDCG, top-ten replacement count, top-one change and distances to the relevant baselines. Additional variables describe cutoff changes, margins, label-hit patterns, prefix length exclusions and repeat checks. All files load with pickle disabled. Original run IDs, document indices, captions, media, weights, embeddings and raw ranking lists are excluded.

[Reference tables](../reference) are comparison targets. The CPU path recomputes statistics from evidence. The GPU path creates fresh evidence directly from model outputs. Historical repeat comparisons in checks.csv and punctuation.csv refer to independently saved baselines. New runs share a single baseline and leave those historical fields empty. They separately verify repeated encoding before saving. Partial reports rank tasks by shift only when all six tasks for that model are present.

| Output | Interpretation |
|---|---|
| conditions, aligned | All free-text conditions and long-form collaboration columns |
| controls | Jina and CLIP metadata conditions, separated by model |
| task_answers, bounds | Primary effects, robustness ranges and paired intervals |
| main, cutoffs | P1 vs. P2 list changes, cutoff sensitivity and fixed-hit subgroup |
| margins, shift_bins | Within-task rank 10–11 gap quartiles and shift quintiles |
| punctuation | Verb vs. period changes in top-ten membership |
| prefix_answers, checks | Matched literal-prefix effects, paired differences from CLIP and exclusions |
