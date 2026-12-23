# Study corpus: the Caesarian corpus and controls

Plain-text Latin, one chapter per row (`ref`, `text`), extracted from TEI XML editions in the
[Perseus Digital Library canonical-latinLit repository](https://github.com/PerseusDL/canonical-latinLit)
at commit `64c1f4f9bd0e152c178c4bb5903b9f7a2beae3c9`. `manifest.csv` lists each text's author, role, edition
editor, word count, source files, and file checksums.

Rebuild it with `python -m stylometry.build_corpus`; the texts and their roles are set in `stylometry/corpus.toml`.

`tagged/` holds the same texts lemmatized and tagged by the Latin BERT tagger in this repo
(`python -m stylometry.tag_corpus`): one row per token with its lemma, part of speech, morphology, and the
model's confidence in the lemma and part of speech. `tagged/summary.csv` gives per-text word, lemma, and
confidence totals. These are model predictions, not hand-checked annotations.

## Licence and attribution

Source texts: Perseus Digital Library, Tufts University, licensed under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).
These derived files are shared under the same licence. Perseus asks that corrections to its texts be offered
back to the project.

## What was changed from the source

- Kept: the author's text, including editorial restorations (`<add>`).
- Removed: editors' notes, section headings, and passages the editor marks as interpolations (`<del>`),
  plus bracket and dagger symbols.
- Whitespace was normalized. Spelling, punctuation, and capitalization are as in the edition.

## Known limitations

- The texts come from different editions: Caesar from the Oxford texts of Holmes (*Gallic War*) and du Pontet
  (*Civil War*), the three disputed *Bella* from Way's Loeb edition, Sallust from Ahlberg, and Nepos from
  Fleckeisen. Editors differ in spelling and punctuation, which can look like differences in style.
- *Gallic War* book 8 (Hirtius) is short, about 6,500 words, and includes his prefatory letter to Balbus
  (ref `8.0`).
- The *Bellum Hispaniense* is about 6,000 words and its transmitted text is notoriously corrupt.
- The tagger's training data includes *Gallic War* books 1–6 (PROIEL treebank) and part of Sallust's
  *Catilina* (Perseus treebank), but none of the disputed texts. It may tag those two texts more accurately,
  which could look like a difference in style. Compare tagging confidence on the *Gallic War* with the
  *Civil War* (Caesar, not in the training data), and check results against features that need no tagger,
  such as raw word forms.
