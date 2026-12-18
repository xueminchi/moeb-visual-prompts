# When the average stays flat, do the same items come back?

On Clotho v2, replacing *Find* with *Retrieve* changed which audio clips appeared in the top ten for **4,033 of 5,225 queries (77.2%)**. A different clip ranked first for 951 queries (18.2%). Mean nDCG@10 moved from 0.0996 to 0.1000. The paired 95% bootstrap interval for the difference was −0.0018 to +0.0026. The average alone gives little indication of how often the retrieved clips changed.

## Extending the comparison to text and audio

We added SciFact, NFCorpus, ArguAna, AudioCaps, Clotho v2 and MACS v2 to the six image and video retrieval tasks. Across the 12 tasks, we kept each gallery fixed and evaluated EmbeddingGemma 2 on the same 46,621 English text queries under each condition.

- **Default versus sentences.** The task-specific MTEB default had higher mean nDCG@10 than all four sentences tested on each task. Of the 48 sentence-minus-default contrasts, 37 had Bonferroni-adjusted intervals entirely below zero.
- **Empty slot versus sentences.** Compared with an empty instruction slot, the primary sentence improved the mean on four tasks and lowered it on eight. The choice of baseline matters.
- **Wording.** Changing one retrieval verb altered top-ten membership for 53.1% to 91.4% of queries across tasks. We wrote the audio prompts because those tasks lacked query instructions in their metadata.

These results describe the tested prompts and galleries. The three exploratory audio-to-text runs use a different query modality and are reported separately. Scores here use the 0–1 scale. The figures use the 0–100 scale for nDCG@10.

[Rank sensitivity figure](paper/shift_and_ranking.pdf) · [Baseline figure](paper/instruction_effects.pdf) · [Full analysis](paper/analysis.pdf) · [Task scores](results/main.csv) · [Adjusted comparisons](results/familywise.csv) · [Prompts](prompts.json) · [Reproduction steps](README.md)
