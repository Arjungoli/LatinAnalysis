# Results: who wrote the continuations of Caesar?

Produced by `python -m stylometry.delta` from the corpus in `corpus/`. `summary.md` has every table;
`validation.csv`, `attribution.csv`, and `attribution_balanced.csv` have per-chunk numbers for every setting.

## Method

Each text is cut into consecutive chunks (1,000, 1,500, or 2,000 words). Words are normalized (lowercase, no
macrons, u/v and i/j merged) and proper names are removed. The features are the 100–500 most frequent words in
the texts of known authorship, which are mostly function words such as *et*, *in*, *ad*, *qui*, *cum*. Burrows'
Delta measures how far a chunk's word frequencies are from each author's average, in standard deviations.

Candidate authors: Caesar (*Gallic War* 1–7, *Civil War*), Hirtius (*Gallic War* 8), and two control authors of
historical prose, Sallust and Nepos. The headline setting (1,500-word chunks, 200 words) was fixed before the
disputed texts were examined; all 12 combinations are reported.

## Findings (word forms)

**The method separates known authors.** Every held-out chunk of a known text was assigned to its author (86 of
86, chance 25%). With a whole work held out, Caesar's *Civil War* was still recognized from the *Gallic War*
alone (45 of 46 chunks), and each Sallust monograph from the other.

**Profile size matters.** With all chunks, every disputed text is nearest to Caesar. But Caesar's profile
averages 46 chunks and Hirtius's only 4, and an average of few chunks is noisier, so texts sit farther from it.
When every author's profile is built from the same number of randomly drawn chunks, the known works are still
attributed correctly (*Civil War* to Caesar in 99% of draws), but the disputed texts change.

**Bellum Alexandrinum: closest to Hirtius.** With balanced profiles it is nearest to Hirtius in 91% of draws at
the headline setting, and nearest to Hirtius in all 12 settings (60–98%). Its distance to its nearest author is
typical of a known author's own other work. This agrees with the traditional attribution to Hirtius.

**Bellum Africum and Bellum Hispaniense: no candidate fits.** Both are farther from every candidate than a known
work is from its own author (5 of 8 and 3 of 3 chunks beyond the 95th percentile of those distances). Their
nearest candidate also changes with the setting. This fits the usual view that they were written by other,
unidentified officers; Delta names the nearest candidate even when the true author is not among them.

## Limitations

The main ones are below; [`LIMITATIONS.md`](../LIMITATIONS.md) has the full list and next steps.

- Hirtius's profile rests on one book of about 6,500 words (3–6 chunks), so his results carry the most
  uncertainty, and the balanced test limits every profile to that size.
- The balanced-profile test was added after the first run showed all texts nearest to Caesar; it is a correction
  for a known bias, not a setting chosen to get a result, and it leaves the known works correctly attributed.
- Book 8 continues Caesar's *Gallic War* and imitates it, and all five Caesarian texts share military subject
  matter; the controls are of a different kind (monograph, biography). A control author of military narrative
  would make the test stricter.
- Caesar's texts and the disputed texts come from different editions (see `corpus/README.md`).
- These results use word forms. Lemma features from the trained tagger (`corpus/tagged/`) add a second view; the
  tagger saw *Gallic War* 1–6 in training, so agreement between the two is the check that it does not drive the
  result.
