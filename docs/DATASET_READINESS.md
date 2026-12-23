# NewsSumm: what was actually found, and how multi-document data is derived

All numbers below come from the actual `NewsSumm Dataset.xlsx` (Zenodo record 17670865) via `main.py profile-raw`
and `main.py cluster-events` (reports in `docs/dataset_reports/`). Paper: Motghare, Agarwal, Agrawal (2025),
*Computers* 14(12), 508, doi 10.3390/computers14120508 (paper license CC BY 4.0). **The dataset's own license on
Zenodo was not verified** (the record could not be opened here) - check it before use/redistribution.

## 1. The file is article-level, not cluster-level
* Sheet "Form Responses 1", 348,766 data rows, 123 columns of which only 6 are populated:
  `newspaper_name, published_date, headline, article_text, human_summary, news_category`.
* **No cluster/event ID, no URL, no annotator ID, no cluster-level reference.** Each row = one article + one summary.
  The paper calls the data multi-document and mentions clusters, but the schema in the file does not contain them.
  (Worth asking the authors / checking the Zenodo description for a cluster file you may not have.)
* Median article 273 words, median summary 92 words; 8,290 articles < 30 words; 7,627 summaries < 20 words
  (the paper states 50-250-word summaries, p10 here is 46, p1 is 11).
* Metadata is noisy: 3,854 distinct newspaper strings (paper: 36 newspapers), 5,081 category strings (33 with >= 100 rows),
  1,355 missing/unparseable dates and 1,194 dates outside 1998-2025.
* Headlines are sometimes corrupted / do not match the article (observed in clusters), so they are not trusted
  for deduplication on their own.
* Duplicates: 305,279 unique article texts among 348,766 rows (max 1,130 copies of one text). In 25,228 duplicated
  groups, 39.7% carry identical summaries (plain duplicate rows) and 15,203 groups have >= 2 *different* summaries
  (several annotators summarised the same article). Many further near-duplicate re-entries differ only in HTML
  entities, casing, punctuation or glued sentences (`workers.Meanwhile`).

## 2. Why naive grouping is invalid
Grouping rows by identical summary, taking one article's summary as a cluster reference, or clustering without removing
near-duplicates would produce single-document or duplicated "clusters" and leak near-identical text across splits.
Example from this data: before near-duplicate collapse, 57% of high-similarity links were re-entries of one article.

## 3. The derivation protocol (utils/event_clustering.py; thresholds in configs/default.yaml)
1. Keep valid dates 1998-2025 and >= 50 words -> 326,616 rows; exact-duplicate collapse -> 286,889 articles.
2. Near-duplicate collapse (TF-IDF cosine >= 0.80 on headline+lead, or on lead alone, or identical headline; +-3 days) -> 263,947 stories.
3. Link distinct stories (0.40 <= cosine < 0.80, +-3 days); components = events; drop events with > 10 stories.
4. Require >= 2 distinct newspapers (names merged at string ratio >= 0.9, e.g. `hindu` ~ `hindus`).
5. Silver cluster reference (~110-130 words): redundancy-aware sentence selection from the members' own human summaries.
6. `split_group` = month of earliest article; splits are made by calendar-month blocks (limits topical leakage).

**Result on this data:** 1,630 clusters; docs per cluster: 2 -> 1,361, 3 -> 195, 4 -> 45, 5+ -> 29; median 667 input
words (p10 318, p90 1,352); mean ~2.15 distinct sources; ~half of the clusters have mean pairwise document similarity
>= 0.6 (heavy redundancy); splits 1,303 / 168 / 159.

## 4. What this benchmark is and is not
* It IS a reproducible, deduplicated, multi-source news-event benchmark built from NewsSumm articles, mostly 2-3 documents
  per cluster, with a **silver** reference (human-written text, but selected automatically - not a human-verified cluster summary).
* It is NOT the official NewsSumm MDS task, is small (1,630 clusters), and is dominated by two-document clusters.
  Say so in the report. Evaluate also against the member summaries (`rougeL_member_mean/max`) as a second view.
* Quality evidence so far is an eyeball check of ~30 random clusters by the author of this code (roughly 80-90% clearly the
  same event; the rest loosely related threads, and two apparent errors turned out to be corrupted headlines over genuinely matching text) - NOT a rigorous audit. Rate `cluster_audit_sample.csv` yourself and report
  the percentage. Thresholds were set by inspection, not tuned against any metric; recall is low by design (precision first).
* If a larger/cleaner benchmark is needed: lower `tau_link` (more recall, less precision), use SBERT instead of TF-IDF
  for linking (not implemented), or obtain true cluster metadata from the dataset authors.
