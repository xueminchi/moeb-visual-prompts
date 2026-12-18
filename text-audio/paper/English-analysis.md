# Task instructions and retrieval quality

## Prompt sensitivity.

We held each retrieval gallery fixed and varied the instruction in EmbeddingGemma 2 across 12 English text-query tasks (46,621 queries). We compared the native MTEB default, an empty instruction slot, and four task-specific sentences. The default yielded the highest mean nDCG@10 on all 12 tasks. Relative to the default, the primary sentence reduced nDCG@10 by 0.13 to 14.60 points on a 0–100 scale. Pointwise 95% paired bootstrap intervals excluded zero on 11 tasks, with SciFact the exception. In a separate sensitivity analysis using Bonferroni-adjusted intervals for all 48 sentence–default contrasts, 37 intervals lay below zero. These included all four sentences on seven tasks.

## The baseline changes the conclusion.

Against the empty slot, the primary sentence improved mean nDCG@10 on four tasks and reduced it on eight. The pointwise intervals lay above zero on two tasks, below zero on four, and crossed zero on six. On Flickr30k, the sentence gained 1.19 points over an empty slot but lost 0.56 points to the default. On ArguAna, it lost 7.62 and 14.60 points, respectively. NFCorpus produced the largest mean cosine distance from the empty-slot embedding (0.1045), yet its score difference was -0.93 points (95% interval [-2.08, 0.16]).

## Ranking stability.

Replacing one retrieval verb in the primary sentence changed top-ten membership for 53.1–91.4% of queries per task. On Clotho, membership changed for 77.2% of queries and the first result changed for 18.2%, while mean nDCG@10 moved by just +0.04 points ([-0.18, 0.25]). A stable mean can therefore conceal changes in the items returned to individual users. These estimates describe a fixed set of prompts, models and galleries. The design does not isolate the effect of instruction length or target modality.

## Design.

We evaluated three text, three image, three audio and three video galleries. Each task used its full evaluation gallery and the same text queries across conditions. We used the MTEB wrapper for `google/embeddinggemma-2`. We preserved the query template, including its separators, when emptying the instruction slot. We then inserted each of four prewritten sentences. The first used the task wording on text and visual retrieval. For text-to-audio, where the task metadata supplied no query prompt, we wrote “Find the audio clip that matches the given caption.” The second sentence changed one retrieval verb. Two further paraphrases varied the syntax. We kept the document representation fixed and re-encoded the queries for each condition.

## Metrics and uncertainty.

We ranked the full gallery by cosine similarity. We measured embedding displacement as mean paired cosine distance and retrieval gain as the change in mean nDCG@10, scaled by 100. We retained the graded relevance judgments of NFCorpus. Wording spread is the largest minus the smallest of the four sentence scores. We report the fraction of queries for which the unordered top-ten set changed and its mean Jaccard similarity. A permutation of the same ten items leaves both measures unchanged.

We resampled paired observations 10,000 times within each task and used percentile intervals. We resampled individual text queries, groups of captions linked by shared positive items for image and audio retrieval, and source video rows for video retrieval. Each estimate weights queries equally within a task. We report each task separately. The intervals condition on the candidate gallery and instructions. A separate sensitivity analysis uses 100,000 draws per task with Bonferroni-adjusted percentile endpoints for the family of 48 sentence–default comparisons. These exploratory comparisons do not account for the selection of tasks or models.
