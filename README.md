# LatinAnalysis

Context-aware lemmatization and parsing is the process of teaching a computer to look at a Latin word inside its full sentence—rather than in isolation—to figure out two things:

Lemmatization: Finding the dictionary headword (the lemma) of an inflected word. For example, mapping fecerant back to faciō.
Morphological & Syntactic Parsing: Identifying the exact grammatical role of that word (tense, mood, voice, case, number, gender) and how it connects to the rest of the sentence.

## Training the tagger

`train.py` fine-tunes [Latin BERT](https://huggingface.co/latincy/latin-bert) to predict each word's lemma,
part of speech, and morphology in context, and to match it to a dictionary definition. It trains on the
Wiktionary word lists in this repository and three Universal Dependencies treebanks (downloaded automatically),
and reports accuracy on held-out data. A GPU is strongly recommended (for example, a free Kaggle GPU notebook).

```bash
pip install -r requirements.txt
python train.py   # writes outputs/latin-bert-multitask/
python predict.py "Gallia est omnis divisa in partes tres"
```

## Latin Reader (web app)

Paste a Latin passage, then hover over or select any word to see its headword, grammar, definition, and the
probability of each likely reading. Passages can be downloaded as CSV, CoNLL-U, or TEI-XML, and short passages
can be shared as a link.

1. Put the trained model in `outputs/latin-bert-multitask/` (the folder `train.py` writes, containing
   `encoder/`, `heads.pt`, `labels.json`, and `gloss_bank.pt`).
2. Install the dependencies and start the server from the project folder:

   ```bash
   pip install -r requirements.txt
   python -m app.server
   ```

3. Open http://127.0.0.1:8000.

To use a model stored elsewhere, set `MODEL_DIR=/path/to/latin-bert-multitask` before starting the server.

The frontend in `web/` is static HTML, CSS, and JavaScript. To host it separately (for example on GitHub Pages),
set `window.LATIN_API` in `web/index.html` to the address of the running API.

## Authorship study: the Caesarian corpus

Who wrote the continuations of Caesar's war commentaries? Book 8 of the *Gallic War* is by Caesar's officer
Aulus Hirtius, but the authors of the *Bellum Alexandrinum*, *Bellum Africum*, and *Bellum Hispaniense* are
unknown; Hirtius is the traditional candidate for the *Alexandrinum*. This study compares their style with
texts of known authorship.

| Role | Texts |
|---|---|
| Known | Caesar, *Gallic War* 1–7 and *Civil War*; Hirtius, *Gallic War* 8 |
| Disputed | *Bellum Alexandrinum*, *Bellum Africum*, *Bellum Hispaniense* |
| Control | Sallust, *Catilina* and *Iugurtha*; Nepos, *Vitae* |

The notebook [`authorship_study.ipynb`](authorship_study.ipynb) runs the whole study from the Perseus texts to
the results, with an explanation at each step (about 5 minutes on a laptop). The same steps from the command line:

Build the corpus (about 173,000 words) from the Perseus Digital Library:

```bash
python -m stylometry.build_corpus
```

The texts are listed in `stylometry/corpus.toml`; to study another author, edit that file. See
[`corpus/README.md`](corpus/README.md) for sources, licence (CC BY-SA 4.0), and limitations.

Then lemmatize and tag every word with the trained model (about a minute on a laptop GPU):

```bash
python -m stylometry.tag_corpus --model-dir outputs/latin-bert-multitask
```

Finally, run the Burrows' Delta analysis. It validates on texts of known authorship, attributes the disputed
texts, and repeats both across chunk sizes and word-list sizes (set in the `[analysis]` section of
`stylometry/corpus.toml`). Lemma features are included when `corpus/tagged/` exists.

```bash
python -m stylometry.delta
```

Findings so far (see [`results/README.md`](results/README.md)): the *Bellum Alexandrinum* is closest in style to
Hirtius, as tradition holds, while the *Bellum Africum* and *Bellum Hispaniense* match none of the candidate
authors. [`LIMITATIONS.md`](LIMITATIONS.md) describes what the study cannot show and the next steps.

## Licence, data, and citation

The code is released under the [MIT License](LICENSE). The Latin texts in `corpus/` come from the Perseus
Digital Library (CC BY-SA 4.0) and the word lists from Wiktionary (CC BY-SA 3.0); the treebanks used to train
the tagger allow non-commercial use only. [`DATA_SOURCES.md`](DATA_SOURCES.md) lists every source with its
licence and citation. To cite this project, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository"
button).