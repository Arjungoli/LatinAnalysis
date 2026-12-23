# Limitations and next steps

## Authorship study

**Small Hirtius sample.** Hirtius's profile rests on a single book of about 6,500 words: 3 to 6 chunks,
depending on chunk size. Delta grows unreliable on small samples (Eder 2015), and the balanced-profile test
limits every author to that size. Results involving Hirtius carry the most uncertainty.

**The balanced test was added after the first run.** The first run put every disputed text nearest to Caesar.
The balanced test corrects a known bias (an average of many chunks sits closer to everything than an average
of few), and it still attributes the known works correctly, but it was not part of the original plan.

**Imitation and shared subject matter.** *Gallic War* 8 was written to continue Caesar's work, and all the
Caesarian texts narrate Roman campaigns. The control authors write other kinds of history (Sallust's
monographs, Nepos's biographies), so they are easier to tell apart from Caesar than a military narrator would be.

**Closed candidate set.** Delta always names the nearest candidate. The study compares distances with those of
known works to flag texts that fit no candidate, but this is a rule of thumb, not a statistical test.

**Editions.** Caesar's texts come from Oxford editions; the three disputed texts from Way's Loeb edition.
Spelling is normalized (u/v, i/j, macrons) to reduce the difference, but editors also differ in punctuation and
word division. The *Bellum Hispaniense* is badly transmitted, and its text is uncertain in many places.

**Lemma features.** The tagger's training data includes *Gallic War* 1–6 and part of Sallust's *Catilina*.
Its confidence is about one point higher on those texts than on unseen ones (0.948 vs. 0.936 for Caesar's
*Civil War*). Lemma-based results should be read alongside the word-form results, which need no tagger.

## Tagger and Latin Reader

- Lemmas and tags are model predictions; about 5–7% of words in the corpus get a lemma confidence below 0.6.
- Definitions come from Wiktionary glosses, which are sometimes incomplete or attached to the wrong sense
  (for example, *amicus* gets the adjective's gloss).
- The Late and Medieval spelling options cover common variants only.
- The training treebanks allow non-commercial use only, so the trained model may not be used commercially.

## Next steps

1. Report the lemma-based Delta results alongside the word-form results.
2. Add a control author of military narrative (for example, Curtius Rufus or Livy's war books) to make the
   test harder.
3. Test whether the *Bellum Africum* is the work of more than one writer with a rolling analysis along the text.
4. Replace the distance rule of thumb with an authorship-verification method such as the General Impostors
   method, which asks "is this text by this author?" rather than "which candidate is nearest?".
5. Check the stability of the results with a second classifier (for example, a linear SVM with cross-validation).

## References

- Burrows, John. 2002. "'Delta': A Measure of Stylistic Difference and a Guide to Likely Authorship."
  *Literary and Linguistic Computing* 17 (3): 267–287.
- Eder, Maciej. 2015. "Does Size Matter? Authorship Attribution, Small Samples, Big Problem."
  *Digital Scholarship in the Humanities* 30 (2): 167–182.
