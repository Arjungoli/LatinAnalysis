# LatinAnalysis

Context-aware lemmatization and parsing is the process of teaching a computer to look at a Latin word inside its full sentence—rather than in isolation—to figure out two things:

Lemmatization: Finding the dictionary headword (the lemma) of an inflected word. For example, mapping fecerant back to faciō.
Morphological & Syntactic Parsing: Identifying the exact grammatical role of that word (tense, mood, voice, case, number, gender) and how it connects to the rest of the sentence.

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