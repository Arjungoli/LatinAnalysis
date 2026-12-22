import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from latin_tagger import (FEATURES, TREEBANKS, LatinMultiTask, apply_rule, build_gloss_dictionary,
                          lemma_rule, load_treebank, load_wiktionary, norm_lemma)

IGNORE = -100
MAX_TOKENS = 128


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="latincy/latin-bert")
    p.add_argument("--gloss-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--treebanks", nargs="*", default=list(TREEBANKS), help="UD treebanks to add (none to skip)")
    p.add_argument("--output", default="outputs/latin-bert-multitask")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--min-rule-count", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="use only N training examples (smoke test)")
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def load_examples(treebanks):
    wiki = load_wiktionary()
    examples = wiki + [s for name in treebanks for s in load_treebank(name)]
    for ex in examples:
        for word, tag in zip(ex["words"], ex["tags"]):
            tag["rule"] = lemma_rule(word, tag["lemma"])
    return wiki, examples


def build_labels(train, min_rule_count):
    tags = [t for ex in train for t in ex["tags"]]
    labels = {feat: sorted({t[feat] for t in tags}) for feat in FEATURES}
    rule_counts = Counter(t["rule"] for t in tags)
    labels["lemma_rule"] = sorted(rule for rule, n in rule_counts.items() if n >= min_rule_count)
    return labels


def encode_glosses(glosses, model_name, device):
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_name, device=str(device))
    emb = st.encode(glosses, batch_size=256, convert_to_tensor=True, normalize_embeddings=True,
                    show_progress_bar=True)
    return emb.float().cpu()


def make_collate(tokenizer, label_index, gloss_index):
    def collate(batch):
        enc = tokenizer([ex["words"] for ex in batch], is_split_into_words=True, truncation=True,
                        max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        word_index = torch.tensor([[-1 if w is None else w for w in enc.word_ids(i)] for i in range(len(batch))])
        n_words = int(word_index.max()) + 1
        kept = [set(row.tolist()) for row in word_index]
        targets = {}
        for task, idx in label_index.items():
            key = "rule" if task == "lemma_rule" else task
            t = torch.full((len(batch), n_words), IGNORE)
            for i, ex in enumerate(batch):
                for j, tag in enumerate(ex["tags"][:n_words]):
                    if j in kept[i]:
                        t[i, j] = idx.get(tag[key], IGNORE)
            targets[task] = t
        gloss = torch.tensor([gloss_index.get(ex["meaning"], IGNORE) for ex in batch])
        return enc["input_ids"], enc["attention_mask"], word_index, targets, gloss
    return collate


def gloss_loss(gloss_vec, gloss_ids, gloss_bank, scale):
    keep = gloss_ids != IGNORE
    if keep.sum() < 2:
        return gloss_vec.sum() * 0
    z, ids = gloss_vec[keep], gloss_ids[keep]
    uniq, target = torch.unique(ids, return_inverse=True)
    return nn.functional.cross_entropy(scale * z @ gloss_bank[uniq].T, target)


@torch.no_grad()
def evaluate(model, examples, collate, labels, gloss_bank, glosses, gloss_dict, device):
    """Per-source word-level accuracy; meaning scores on Wiktionary entries."""
    model.eval()
    correct, total = defaultdict(Counter), defaultdict(Counter)
    loader = DataLoader(examples, batch_size=128, collate_fn=collate)
    offset = 0
    for input_ids, mask, word_index, targets, gloss_ids in loader:
        batch = examples[offset: offset + len(input_ids)]
        offset += len(input_ids)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, gloss_vec = model(input_ids.to(device), mask.to(device), word_index.to(device))
        preds = {t: l.argmax(-1).cpu() for t, l in logits.items()}
        top5 = (gloss_vec.float() @ gloss_bank.T).topk(5, dim=-1).indices.cpu()
        for i, ex in enumerate(batch):
            src = ex["source"]
            kept = set(word_index[i].tolist())
            for j, (word, tag) in enumerate(zip(ex["words"], ex["tags"])):
                if j not in kept:
                    continue
                for feat in FEATURES:
                    total[src][feat] += 1
                    correct[src][feat] += labels[feat][preds[feat][i, j]] == tag[feat]
                lemma = apply_rule(word, labels["lemma_rule"][preds["lemma_rule"][i, j]])
                total[src]["lemma"] += 1
                correct[src]["lemma"] += norm_lemma(lemma) == norm_lemma(tag["lemma"])
            if gloss_ids[i] != IGNORE:
                truth = gloss_ids[i].item()
                total[src]["meaning@1"] += 1
                total[src]["meaning@5"] += 1
                total[src]["meaning_lookup"] += 1
                correct[src]["meaning@1"] += top5[i, 0].item() == truth
                correct[src]["meaning@5"] += truth in top5[i].tolist()
                looked_up = gloss_dict.get(norm_lemma(lemma)) or glosses[top5[i, 0]]
                correct[src]["meaning_lookup"] += looked_up == glosses[truth]
    model.train()
    return {src: {m: correct[src][m] / total[src][m] for m in total[src]} for src in total}


def show(name, metrics):
    for src, m in metrics.items():
        print(f"  {name} {src}:", {k: round(v, 4) for k, v in m.items()})


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    wiki, examples = load_examples(args.treebanks)
    splits = {s: [ex for ex in examples if ex["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        splits = {s: random.sample(v, min(len(v), args.limit if s == "train" else args.limit // 2))
                  for s, v in splits.items()}
    for s, v in splits.items():
        print(s, dict(Counter(ex["source"] for ex in v)))
    print("device:", device)

    labels = build_labels(splits["train"], args.min_rule_count)
    label_index = {task: {v: i for i, v in enumerate(vals)} for task, vals in labels.items()}
    glosses = sorted({ex["meaning"] for ex in wiki if ex["meaning"]})
    gloss_index = {g: i for i, g in enumerate(glosses)}
    gloss_dict = build_gloss_dictionary(wiki)
    print(f"{len(labels['lemma_rule'])} lemma rules, {len(glosses)} distinct glosses, "
          f"{len(gloss_dict)} lemmas in gloss dictionary")
    gloss_bank = encode_glosses(glosses, args.gloss_model, device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = LatinMultiTask(args.model, {t: len(v) for t, v in labels.items()}, gloss_bank.shape[1]).to(device)
    gloss_bank = gloss_bank.to(device)
    collate = make_collate(tokenizer, label_index, gloss_index)
    train_loader = DataLoader(splits["train"], batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": args.head_lr},
    ], weight_decay=0.01)
    steps = args.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE)
    evaluate_split = lambda s: evaluate(model, splits[s], collate, labels, gloss_bank, glosses, gloss_dict, device)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        bar = tqdm(train_loader, desc=f"epoch {epoch}")
        for input_ids, mask, word_index, targets, gloss_ids in bar:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits, gloss_vec = model(input_ids.to(device), mask.to(device), word_index.to(device))
                loss = sum(ce(logits[t].flatten(0, 1).float(), y.to(device).flatten()) for t, y in targets.items())
                loss = loss + gloss_loss(gloss_vec.float(), gloss_ids.to(device), gloss_bank,
                                         model.logit_scale.exp().clamp(max=100))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            bar.set_postfix(loss=f"{loss.item():.3f}")

        val = evaluate_split("val")
        print(f"epoch {epoch} validation:")
        show("val", val)
        score = np.mean([v for m in val.values() for v in m.values()])
        if score > best:
            best = score
            model.encoder.save_pretrained(out / "encoder")
            tokenizer.save_pretrained(out / "encoder")
            torch.save(model.head_state_dict(), out / "heads.pt")
            print(f"  saved best checkpoint (mean validation score {score:.4f})")

    model.load_state_dict(torch.load(out / "heads.pt", map_location=device), strict=False)
    model.encoder = model.encoder.from_pretrained(out / "encoder").to(device)
    test = evaluate_split("test")
    print("test:")
    show("test", test)

    torch.save(gloss_bank.cpu(), out / "gloss_bank.pt")
    (out / "labels.json").write_text(json.dumps({
        "labels": labels, "glosses": glosses, "gloss_dim": gloss_bank.shape[1], "gloss_dictionary": gloss_dict,
    }, ensure_ascii=False))
    (out / "metrics.json").write_text(json.dumps({"val_best_mean": best, "test": test}, indent=2))
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()
