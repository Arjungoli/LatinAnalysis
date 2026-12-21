import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from latin_tagger import FEATURES, LatinMultiTask, apply_rule, lemma_rule, load_rows, split_of

IGNORE = -100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="latincy/latin-bert")
    p.add_argument("--gloss-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--output", default="outputs/latin-bert-multitask")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--min-rule-count", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="use only N training rows (smoke test)")
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def build_labels(train_rows, min_rule_count):
    labels = {feat: sorted({r[feat] for r in train_rows}) for feat in FEATURES}
    rule_counts = Counter(r["rule"] for r in train_rows)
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
        enc = tokenizer([r["word"] for r in batch], padding=True, truncation=True,
                        max_length=24, return_tensors="pt")
        targets = {
            task: torch.tensor([idx.get(r["rule"] if task == "lemma_rule" else r[task], IGNORE)
                                for r in batch])
            for task, idx in label_index.items()
        }
        gloss = torch.tensor([gloss_index.get(r["meaning"], IGNORE) for r in batch])
        return enc["input_ids"], enc["attention_mask"], targets, gloss
    return collate


def gloss_loss(gloss_vec, gloss_ids, gloss_bank, scale):
    keep = gloss_ids != IGNORE
    if keep.sum() < 2:
        return gloss_vec.sum() * 0
    z, ids = gloss_vec[keep], gloss_ids[keep]
    uniq, target = torch.unique(ids, return_inverse=True)
    sims = scale * z @ gloss_bank[uniq].T
    return nn.functional.cross_entropy(sims, target)


@torch.no_grad()
def evaluate(model, loader, labels, gloss_bank, device, rows):
    model.eval()
    correct, total = Counter(), Counter()
    lemma_ok = gloss_top1 = gloss_top5 = gloss_n = 0
    offset = 0
    for input_ids, mask, targets, gloss_ids in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, gloss_vec = model(input_ids.to(device), mask.to(device))
        for task, t in targets.items():
            if task == "lemma_rule":
                continue
            pred = logits[task].argmax(-1).cpu()
            correct[task] += (pred == t).sum().item()
            total[task] += len(t)
        rules = logits["lemma_rule"].argmax(-1).cpu().tolist()
        for i, rule_id in enumerate(rules):
            r = rows[offset + i]
            lemma_ok += apply_rule(r["word"], labels["lemma_rule"][rule_id]).lower() == r["lemma"].lower()
        keep = gloss_ids != IGNORE
        if keep.any():
            top5 = (gloss_vec.float()[keep.to(device)] @ gloss_bank.T).topk(5, dim=-1).indices.cpu()
            truth = gloss_ids[keep].unsqueeze(1)
            gloss_top1 += (top5[:, :1] == truth).sum().item()
            gloss_top5 += (top5 == truth).any(1).sum().item()
            gloss_n += keep.sum().item()
        offset += len(rules)
    metrics = {task: correct[task] / total[task] for task in total}
    metrics["lemma"] = lemma_ok / len(rows)
    metrics["meaning@1"] = gloss_top1 / max(gloss_n, 1)
    metrics["meaning@5"] = gloss_top5 / max(gloss_n, 1)
    model.train()
    return metrics


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    for r in rows:
        r["rule"] = lemma_rule(r["word"], r["lemma"])
    splits = {s: [r for r in rows if split_of(r["lemma"]) == s] for s in ("train", "val", "test")}
    if args.limit:
        splits = {s: random.sample(v, min(len(v), args.limit if s == "train" else args.limit // 4))
                  for s, v in splits.items()}
    print({s: len(v) for s, v in splits.items()}, "on", device)

    labels = build_labels(splits["train"], args.min_rule_count)
    label_index = {task: {v: i for i, v in enumerate(vals)} for task, vals in labels.items()}
    glosses = sorted({r["meaning"] for r in rows if r["meaning"]})
    gloss_index = {g: i for i, g in enumerate(glosses)}
    print(f"{len(labels['lemma_rule'])} lemma rules, {len(glosses)} distinct glosses")
    gloss_bank = encode_glosses(glosses, args.gloss_model, device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = LatinMultiTask(args.model, {t: len(v) for t, v in labels.items()}, gloss_bank.shape[1]).to(device)
    gloss_bank = gloss_bank.to(device)

    collate = make_collate(tokenizer, label_index, gloss_index)
    train_loader = DataLoader(splits["train"], batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    eval_loaders = {s: DataLoader(splits[s], batch_size=256, collate_fn=collate) for s in ("val", "test")}

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": args.head_lr},
    ], weight_decay=0.01)
    steps = args.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        bar = tqdm(train_loader, desc=f"epoch {epoch}")
        for input_ids, mask, targets, gloss_ids in bar:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits, gloss_vec = model(input_ids.to(device), mask.to(device))
                loss = sum(ce(logits[t].float(), y.to(device)) for t, y in targets.items())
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

        val = evaluate(model, eval_loaders["val"], labels, gloss_bank, device, splits["val"])
        print(f"epoch {epoch} val:", {k: round(v, 4) for k, v in val.items()})
        score = np.mean(list(val.values()))
        if score > best:
            best = score
            model.encoder.save_pretrained(out / "encoder")
            tokenizer.save_pretrained(out / "encoder")
            torch.save(model.head_state_dict(), out / "heads.pt")
            print(f"  saved best checkpoint (mean val score {score:.4f})")

    model.load_state_dict(torch.load(out / "heads.pt", map_location=device), strict=False)
    model.encoder = model.encoder.from_pretrained(out / "encoder").to(device)
    test = evaluate(model, eval_loaders["test"], labels, gloss_bank, device, splits["test"])
    print("test:", {k: round(v, 4) for k, v in test.items()})

    torch.save(gloss_bank.cpu(), out / "gloss_bank.pt")
    (out / "labels.json").write_text(json.dumps({"labels": labels, "glosses": glosses,
                                                 "gloss_dim": gloss_bank.shape[1]}, ensure_ascii=False))
    (out / "metrics.json").write_text(json.dumps({"val_best_mean": best, "test": test}, indent=2))
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()
