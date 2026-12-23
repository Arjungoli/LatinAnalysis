import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from latin_tagger import (DATA_DIR, EMPTY, FEATURES, LatinMultiTask, apply_rule, build_gloss_dictionary,
                          load_wiktionary, norm_lemma, tokenize_words)


def load(model_dir, device, rebuild_glosses=True):
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "labels.json").read_text())
    model = LatinMultiTask(model_dir / "encoder", {t: len(v) for t, v in meta["labels"].items()}, meta["gloss_dim"])
    model.load_state_dict(torch.load(model_dir / "heads.pt", map_location=device), strict=False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "encoder")
    gloss_bank = torch.load(model_dir / "gloss_bank.pt", map_location=device)
    if rebuild_glosses and (DATA_DIR / "wiki_latin_data_v3.csv").exists():
        # The dictionary isn't learned, so rebuild it to pick up gloss-cleaning fixes without retraining.
        meta["gloss_dictionary"] = build_gloss_dictionary(load_wiktionary())
    return model.to(device).eval(), tokenizer, meta, gloss_bank


@torch.no_grad()
def analyze(text, model, tokenizer, meta, gloss_bank, device):
    """Analyze every word of `text` in context."""
    labels, words = meta["labels"], tokenize_words(text)
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
    word_index = torch.tensor([[-1 if w is None else w for w in enc.word_ids()]])
    logits, _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), word_index.to(device))
    results = []
    for j, word in enumerate(words[: logits["POS"].shape[1]]):
        tags = {f: labels[f][logits[f][0, j].argmax().item()] for f in FEATURES}
        lemma = apply_rule(word, labels["lemma_rule"][logits["lemma_rule"][0, j].argmax().item()])
        if tags["POS"] == "PROPN":
            lemma = lemma[:1].upper() + lemma[1:]
        result = {"word": word, "lemma": lemma, **{f: t for f, t in tags.items() if t != EMPTY}}
        if tags["POS"] != "PUNCT":
            meaning = meta["gloss_dictionary"].get(norm_lemma(lemma))
            if meaning:
                result.update(meaning=meaning, meaning_source="dictionary")
            else:
                # Lemma not in the dictionary: ask the model for the closest gloss for this word alone.
                single = tokenizer([word], is_split_into_words=True, return_tensors="pt")
                idx = torch.tensor([[-1 if w is None else w for w in single.word_ids()]])
                _, vec = model(single["input_ids"].to(device), single["attention_mask"].to(device), idx.to(device))
                result.update(meaning=meta["glosses"][(vec @ gloss_bank.T).argmax().item()], meaning_source="model")
        results.append(result)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Each argument is analyzed as one text (quote whole sentences).")
    p.add_argument("texts", nargs="+")
    p.add_argument("--model-dir", default="outputs/latin-bert-multitask")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load(args.model_dir, device)
    for text in args.texts:
        for r in analyze(text, *loaded, device):
            print(json.dumps(r, ensure_ascii=False))
