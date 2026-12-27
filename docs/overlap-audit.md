# Overlap audit: ComTrackB adapter vs. the public validation set

**Question.** ComTrackB's published LoRA adapter scored about 0.74 average MRA on our
158-row validation set (our prompt, our scorer). Is that a fair estimate of
generalisation?

**Method.** Compare the `video_id` values in ComTrackB's published frozen predictions
(`1.Code/outputs/predictions-FROZEN.json`, 3,289 rows, 568 videos — the pool they
pseudo-labelled and trained on) with the `video_id` values of our validation run.
Plain set intersection; no model was run.

**Result (video level).** All 24 validation videos (29 internet, 74 simulation,
18 segmentation, 37 lab rows = 158 rows) also appear in ComTrackB's training pool.

**What this does not show.** ComTrackB's outputs carry no question text, and its row ids
are not in the same id space as our validation CSV (only 3 of 158 ids agree on
`video_id`), so *row-level* overlap cannot be decided from public files. Their training
targets were teacher pseudo-labels, not our validation ground truth.

**Conclusion.** Treat 0.74 as **contaminated at the video level**: the adapter was
fine-tuned on questions about the same clips. It is not a clean generalisation
estimate, and it is not comparable with their reported 0.866 test score. The
base-model results (≈0.42) are unaffected, since that model never saw this data.

**Effect on our own distilled model.** Our training set left out every family of the 24 validation videos
(298 rows dropped, 2,991 kept, 0 validation families left), so our model never saw these clips. But its labels
came from ComTrackB, which had trained on them. The leak is indirect and its size is unknown, so the gain of
+0.092 is not a clean result either.

Reproduce: intersect `video_id` sets from the two files named above.
