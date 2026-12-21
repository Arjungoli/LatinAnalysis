import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from latin_tagger import EMPTY, FEATURES, LatinMultiTask, apply_rule


def load(model_dir, device):
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "labels.json").read_text())
    labels = meta["labels"]
    model = LatinMultiTask(model_dir / "encoder", {t: len(v) for t, v in labels.items()}, meta["gloss_dim"])
    model.load_state_dict(torch.load(model_dir / "heads.pt", map_location=device), strict=False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "encoder")
    gloss_bank = torch.load(model_dir / "gloss_bank.pt", map_location=device)
    return model.to(device).eval(), tokenizer, labels, meta["glosses"], gloss_bank


@torch.no_grad()
def analyze(words, model, tokenizer, labels, glosses, gloss_bank, device):
    enc = tokenizer(words, padding=True, truncation=True, max_length=24, return_tensors="pt").to(device)
    logits, gloss_vec = model(enc["input_ids"], enc["attention_mask"])
    best_gloss = (gloss_vec @ gloss_bank.T).argmax(-1).tolist()
    results = []
    for i, word in enumerate(words):
        tags = {f: labels[f][logits[f][i].argmax().item()] for f in FEATURES}
        rule = labels["lemma_rule"][logits["lemma_rule"][i].argmax().item()]
        results.append({
            "word": word,
            "lemma": apply_rule(word, rule),
            **{f: t for f, t in tags.items() if t != EMPTY},
            "meaning": glosses[best_gloss[i]],
        })
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("words", nargs="+")
    p.add_argument("--model-dir", default="outputs/latin-bert-multitask")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for r in analyze(args.words, *load(args.model_dir, device), device):
        print(json.dumps(r, ensure_ascii=False))
