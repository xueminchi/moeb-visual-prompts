# Does adding “spoken” improve image-to-speech retrieval?

On the same 120 images, all four task sentences beat EmbeddingGemma 2’s default for both human and synthetic speech. **All four still beat the default after we removed “spoken”.** Adding that word changed mean nDCG@10 by −0.14 points for human speech and +0.36 for synthetic speech, averaged over four matched pairs. Both paired 95% intervals include zero.

[Full six-direction figure](figures/coco_spoken.pdf) · [Prompts and scores](results/conditions.csv) · [Per-query ranks](results/per_query.csv) · [Methods](methods.md) · [CPU replay](#cpu-replay)

![Mean scores and changes from inserting spoken for text, human speech and synthetic speech on the same 120 image queries.](figures/spoken_pairs.png)

We ran this independent follow-up after [nahatav reported gains for image-to-audio retrieval in MTEB #5363](https://github.com/embeddings-benchmark/mteb/issues/5363#issuecomment-7904591519). We used our own rewrites and implementation. All numbers here come from our runs. These results cover one model and one small, fixed candidate pool.

## Holding the wording fixed

For example, we compared “Find the caption that describes this image.” with “Find the **spoken** caption that describes this image.” Each pair differs by one word. The compact figure above averages the four paired changes per image before resampling images. Scores and changes are rounded independently.

| Image retrieval target | Default | caption | spoken caption | written caption | Change from adding spoken [95% CI] |
|---|---:|---:|---:|---:|---:|
| Text | 97.97 | 97.86 | 97.94 | 97.86 | +0.08 [−0.30, +0.53] |
| Human speech | 93.34 | 95.11 | 94.97 | 95.45 | −0.14 [−0.44, +0.14] |
| Synthetic speech | 91.74 | 93.82 | 94.19 | 93.93 | +0.36 [−0.12, +0.96] |

The first template was the primary comparison. When we added “spoken”, the top-ten set changed for 69 of 120 human-speech searches and 49 of 120 synthetic-speech searches. With just one relevant item per query, nDCG@10 changed on only two and four queries, respectively. [Five primary tests](results/primary.csv) cover three targets and two differences relative to the text target. None passed Holm correction at 0.05. The four-template averages are descriptive.

## All six directions

Panel A compares the task sentence and three rewrites against the wrapper default, `search result`. Panel B isolates the word “spoken” in the first template. For speech-to-image queries, the adjective describes the input. For image-to-speech queries, it describes the target.

![Six retrieval directions with prompt ranges and the first-template paired word contrast.](figures/coco_spoken.png)

The default led all four task sentences for text-to-image and human-speech-to-image retrieval. For image-to-text, two sentences edged ahead of the default. For synthetic-speech-to-image, one did. [Summary](results/summary.csv) · [Paired comparisons](results/comparisons.csv) · [Matched templates](results/secondary.csv) · [Prompt families](results/family.csv) · [Compact PDF](figures/spoken_pairs.pdf)

## CPU replay

From the repository root, in a Python 3.12 environment on Linux or macOS, run the following commands.

```sh
python -m pip install -r coco-modal-equiv/requirements.txt
sh coco-modal-equiv/replay.sh
```

After installation the replay runs offline without model weights, media or a GPU. It checks hashes and reconstructs all 10,080 rankings from saved score matrices, compares 84 conditions with the initial run, verifies seven CSVs and regenerates both figures in a fresh directory under `coco-modal-equiv/runs/`. See [methods](methods.md#rerun-the-model) to run inference on a GPU.
