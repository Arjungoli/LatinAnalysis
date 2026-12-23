# Burrows' Delta results

## Features: forms, 1500-word chunks, 200 most frequent words

### Validation on texts of known authorship

| Test | Author | Correct | Accuracy |
|---|---|---|---|
| leave-one-chunk-out | Caesar | 46/46 | 100% |
| leave-one-chunk-out | Hirtius | 4/4 | 100% |
| leave-one-chunk-out | Nepos | 17/17 | 100% |
| leave-one-chunk-out | Sallust | 19/19 | 100% |
| leave-one-chunk-out | all | 86/86 | 100% |
| leave-one-work-out | Caesar | 45/46 | 98% |
| leave-one-work-out | Sallust | 19/19 | 100% |
| leave-one-work-out | all | 64/65 | 98% |

Chance level with 4 authors is 25%.

### Held-out chunks: true author (rows) vs. predicted (columns)

| | Caesar | Hirtius | Nepos | Sallust |
|---|---|---|---|---|
| Caesar | 46 | 0 | 0 | 0 |
| Hirtius | 0 | 4 | 0 | 0 |
| Nepos | 0 | 0 | 17 | 0 |
| Sallust | 0 | 0 | 0 | 19 |

### Disputed texts

| Text | Chunks | Nearest author (chunk votes) | Mean Delta: Caesar | Mean Delta: Hirtius | Mean Delta: Nepos | Mean Delta: Sallust |
|---|---|---|---|---|---|---|
| bellum_alexandrinum | 6 | Caesar 4, Hirtius 2 | **0.747** | 0.793 | 0.881 | 0.897 |
| bellum_africum | 8 | Caesar 8 | **0.892** | 0.948 | 1.054 | 1.035 |
| bellum_hispaniense | 3 | Caesar 3 | **1.005** | 1.080 | 1.086 | 1.176 |

### Balanced profiles

Each author's profile is the mean of 4 randomly drawn chunks (the smallest author's count), redrawn 500 times; cells are the share of draws in which that author is nearest. Known works are held out of their author's profile.

| Text | Caesar | Hirtius | Nepos | Sallust |
|---|---|---|---|---|
| caesar_bc | 99% | 1% | 0% | 0% |
| caesar_bg_1-7 | 100% | 0% | 0% | 0% |
| sallust_catilina | 0% | 0% | 0% | 100% |
| sallust_iugurtha | 0% | 0% | 0% | 100% |
| bellum_alexandrinum | 9% | 91% | 0% | 0% |
| bellum_africum | 38% | 62% | 0% | 0% |
| bellum_hispaniense | 71% | 28% | 1% | 0% |

### Is the nearest author close enough?

Delta always names the nearest candidate, even if the true author is not among them. For comparison: chunks of a known work, held out of the profile, sit this far from their own author.

- Known work, own author (leave-one-work-out): median 0.734, 95th percentile 0.879, maximum 0.952
- bellum_alexandrinum, nearest author: median 0.738; 0 of 6 chunks beyond the known 95th percentile
- bellum_africum, nearest author: median 0.916; 5 of 8 chunks beyond the known 95th percentile
- bellum_hispaniense, nearest author: median 1.011; 3 of 3 chunks beyond the known 95th percentile

## Robustness across settings

Leave-one-chunk-out accuracy, and each disputed text's nearest author by mean Delta, for every setting. In each disputed-text cell, the first name uses all chunks per author; the second uses balanced profiles (with the share of draws).

| Features | Chunk words | MFW | Accuracy | Hirtius-chunk accuracy | bellum_alexandrinum | bellum_africum | bellum_hispaniense |
|---|---|---|---|---|---|---|---|
| form | 1000 | 100 | 100% | 6/6 | Caesar / Hirtius 98% | Caesar / Caesar 64% | Caesar / Caesar 74% |
| form | 1000 | 200 | 99% | 6/6 | Caesar / Hirtius 87% | Caesar / Hirtius 54% | Caesar / Caesar 86% |
| form | 1000 | 300 | 100% | 6/6 | Caesar / Hirtius 83% | Caesar / Caesar 50% | Caesar / Caesar 95% |
| form | 1000 | 500 | 100% | 6/6 | Caesar / Hirtius 91% | Caesar / Caesar 74% | Caesar / Caesar 85% |
| form | 1500 | 100 | 100% | 4/4 | Caesar / Hirtius 98% | Caesar / Caesar 83% | Caesar / Caesar 88% |
| form | 1500 | 200 | 100% | 4/4 | Caesar / Hirtius 91% | Caesar / Hirtius 62% | Caesar / Caesar 71% |
| form | 1500 | 300 | 100% | 4/4 | Caesar / Hirtius 84% | Caesar / Caesar 56% | Caesar / Caesar 88% |
| form | 1500 | 500 | 100% | 4/4 | Caesar / Hirtius 81% | Caesar / Caesar 83% | Caesar / Caesar 78% |
| form | 2000 | 100 | 100% | 3/3 | Caesar / Hirtius 91% | Caesar / Caesar 80% | Caesar / Caesar 71% |
| form | 2000 | 200 | 100% | 3/3 | Caesar / Hirtius 79% | Caesar / Caesar 58% | Caesar / Caesar 59% |
| form | 2000 | 300 | 100% | 3/3 | Caesar / Hirtius 60% | Caesar / Caesar 70% | Caesar / Caesar 86% |
| form | 2000 | 500 | 100% | 3/3 | Caesar / Hirtius 68% | Caesar / Caesar 93% | Caesar / Caesar 81% |
