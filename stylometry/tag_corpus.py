"""Lemmatize and tag every token of the study corpus with the trained Latin BERT tagger.

Usage:  python -m stylometry.tag_corpus [--model-dir outputs/latin-bert-multitask] [--corpus corpus]

Writes corpus/tagged/<text id>.tsv (one row per token) and corpus/tagged/summary.csv.
"""
import argparse
import csv
import re
import sys
import time
import unicodedata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from latin_tagger import EMPTY, FEATURES, apply_rule  # noqa: E402
from predict import load  # noqa: E402

TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]")
SENTENCE_END = {".", "?", "!", ";", ":"}
MAX_WORDS = 60
LOW_CONFIDENCE = 0.6
COLUMNS = ["ref", "sent", "token", "lemma", "pos", "lemma_conf", "pos_conf"] + FEATURES[1:]


def model_form(token):
    stripped = "".join(c for c in unicodedata.normalize("NFD", token) if not unicodedata.combining(c))
    return stripped.replace("j", "i").replace("J", "I")


def sentences(rows):
    """(ref, sentence index, tokens) for each sentence; long sentences are cut into MAX_WORDS pieces."""
    out, index = [], 0
    for row in rows:
        current = []
        for token in TOKEN.findall(row["text"]):
            current.append(token)
            if token in SENTENCE_END or len(current) >= MAX_WORDS:
                out.append((row["ref"], index, current))
                index, current = index + 1, []
        if current:
            out.append((row["ref"], index, current))
            index += 1
    return out


@torch.no_grad()
def tag_batch(batch, model, tokenizer, labels, device):
    enc = tokenizer([[model_form(t) for t in toks] for _, _, toks in batch], is_split_into_words=True,
                    truncation=True, max_length=512, padding=True, return_tensors="pt")
    word_index = torch.tensor([[-1 if w is None else w for w in enc.word_ids(i)] for i in range(len(batch))])
    logits, _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), word_index.to(device))
    probs = {task: l.float().softmax(-1).cpu() for task, l in logits.items()}
    rows = []
    for i, (ref, sent, toks) in enumerate(batch):
        for j, token in enumerate(toks):
            if not token[0].isalpha():
                rows.append([ref, sent, token, token, "NUM" if token.isdigit() else "PUNCT", 1.0, 1.0]
                            + [""] * (len(FEATURES) - 1))
                continue
            conf, k = probs["lemma_rule"][i, j].max(-1)
            pos_conf, pos_k = probs["POS"][i, j].max(-1)
            pos = labels["POS"][pos_k]
            lemma = apply_rule(model_form(token), labels["lemma_rule"][k])
            if pos == "PROPN":
                lemma = lemma[:1].upper() + lemma[1:]
            feats = [labels[f][probs[f][i, j].argmax().item()] for f in FEATURES[1:]]
            rows.append([ref, sent, token, lemma, pos, round(conf.item(), 3), round(pos_conf.item(), 3)]
                        + [v if v != EMPTY else "" for v in feats])
    return rows


def tag_text(path, model, tokenizer, labels, device, batch_size):
    with open(path, encoding="utf-8") as f:
        sents = sentences(list(csv.DictReader(f, delimiter="\t")))
    order = sorted(range(len(sents)), key=lambda i: len(sents[i][2]))  # similar lengths batch efficiently
    tagged = {}
    for start in range(0, len(order), batch_size):
        batch = [sents[i] for i in order[start:start + batch_size]]
        for row in tag_batch(batch, model, tokenizer, labels, device):
            tagged.setdefault(row[1], []).append(row)
    rows = [row for s in sorted(tagged) for row in tagged[s]]
    expected = sum(len(toks) for _, _, toks in sents)
    if len(rows) != expected:
        raise RuntimeError(f"{path.name}: tagged {len(rows)} of {expected} tokens (sentence longer than 512 subwords?)")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-dir", default=ROOT / "outputs" / "latin-bert-multitask")
    p.add_argument("--corpus", default=ROOT / "corpus")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    corpus = Path(args.corpus)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model, tokenizer, meta, _ = load(args.model_dir, device, rebuild_glosses=False)
    labels = meta["labels"]
    out_dir = corpus / "tagged"
    out_dir.mkdir(exist_ok=True)

    with open(corpus / "manifest.csv", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    summary = []
    for entry in manifest:
        started = time.time()
        rows = tag_text(corpus / f"{entry['id']}.tsv", model, tokenizer, labels, device, args.batch_size)
        with open(out_dir / f"{entry['id']}.tsv", "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        words = [r for r in rows if r[2][0].isalpha()]
        low = sum(1 for r in words if r[5] < LOW_CONFIDENCE)
        summary.append({
            "id": entry["id"], "author": entry["author"], "role": entry["role"],
            "sentences": len({r[1] for r in rows}), "words": len(words),
            "lemmas": len({r[3].lower() for r in words}),
            "mean_lemma_conf": round(sum(r[5] for r in words) / len(words), 3),
            "low_conf_share": round(low / len(words), 3),
        })
        s = summary[-1]
        print(f"{s['id']:22s} {s['words']:6d} words {s['lemmas']:5d} lemmas  "
              f"mean lemma confidence {s['mean_lemma_conf']:.3f}  below {LOW_CONFIDENCE}: {s['low_conf_share']:.1%}  "
              f"({time.time() - started:.0f}s)")
    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"wrote {out_dir}/")


if __name__ == "__main__":
    main()
