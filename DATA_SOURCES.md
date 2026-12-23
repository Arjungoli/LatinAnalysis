# Data sources and licences

## Included in this repository

| Data | Source | Licence | Used for |
|---|---|---|---|
| `corpus/` | Perseus Digital Library, [canonical-latinLit](https://github.com/PerseusDL/canonical-latinLit), commit `64c1f4f` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Authorship study |
| `wiki_latin_data_v1/2/3.csv` | [EnhancedLatinLemmaDataset](https://huggingface.co/datasets/bestroi/EnhancedLatinLemmaDataset) (bestroi), scraped from Wiktionary | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | Tagger training, definitions |

Derived files (`corpus/tagged/`, `results/`) are shared under CC BY-SA 4.0, the licence of the texts they come
from. Perseus asks that corrections to its texts be offered back to the project.

## Downloaded when the code runs (not included)

| Data | Source | Licence | Used for |
|---|---|---|---|
| UD Latin-Perseus treebank | [UniversalDependencies/UD_Latin-Perseus](https://github.com/UniversalDependencies/UD_Latin-Perseus) | CC BY-NC-SA 2.5 | Tagger training |
| UD Latin-PROIEL treebank | [UniversalDependencies/UD_Latin-PROIEL](https://github.com/UniversalDependencies/UD_Latin-PROIEL) | CC BY-NC-SA 3.0 | Tagger training |
| UD Latin-ITTB treebank | [UniversalDependencies/UD_Latin-ITTB](https://github.com/UniversalDependencies/UD_Latin-ITTB) | CC BY-NC-SA 3.0 | Tagger training |
| Latin BERT | [latincy/latin-bert](https://huggingface.co/latincy/latin-bert) | MIT | Tagger base model |
| all-MiniLM-L6-v2 | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache 2.0 | Definition matching |

The three treebanks allow non-commercial use only. The trained tagger (`outputs/`, not included) learned from
them, so share it for non-commercial use only.

## Citations

- Perseus Digital Library. Gregory R. Crane, editor-in-chief. Tufts University.
  https://www.perseus.tufts.edu; texts from https://github.com/PerseusDL/canonical-latinLit.
- Bamman, David, and Patrick J. Burns. 2020. "Latin BERT: A Contextual Language Model for Classical Philology."
  arXiv:2009.10053.
- Burrows, John. 2002. "'Delta': A Measure of Stylistic Difference and a Guide to Likely Authorship."
  *Literary and Linguistic Computing* 17 (3): 267–287.
- Universal Dependencies treebanks: each treebank's README gives the papers to cite.

Editions of the corpus texts (from the Perseus TEI headers):

| Text | Editor |
|---|---|
| Caesar, *De Bello Gallico* (incl. Hirtius, book 8) | T. Rice Holmes (Oxford) |
| Caesar, *De Bello Civili* | Renatus du Pontet (Oxford) |
| *Bellum Alexandrinum*, *Africum*, *Hispaniense* | A. G. Way (Loeb) |
| Sallust, *Catilina*, *Iugurtha* | Axel W. Ahlberg |
| Nepos, *Vitae* | Albert Fleckeisen |
