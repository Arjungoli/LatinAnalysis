import csv
import hashlib
import math
import re
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel

DATA_DIR = Path(__file__).resolve().parent
FEATURES = ["POS", "Tense", "Voice", "Mood", "Number", "Person", "Case", "Gender"]
EMPTY = "_"

# v2/v3 spell tags out; map them back to the v1 (Universal Dependencies) codes.
# v2/v3 also mislabel the imperative mood "Imp" as "Imperfect".
TAG_MAP = {
    "Noun": "NOUN", "Proper Noun": "PROPN", "Adjective": "ADJ", "Verb": "VERB",
    "Adverb": "ADV", "Preposition": "ADP",
    "Present": "Pres", "Future": "Fut",
    "Active": "Act", "Passive": "Pass",
    "Indicative": "Ind", "Imperfect": "Imp", "Subjunctive": "Sub",
    "Singular": "Sing", "Plural": "Plur",
    "Nominative": "Nom", "Accusative": "Acc", "Genitive": "Gen",
    "Dative": "Dat", "Ablative": "Abl",
    "Masculine": "Masc", "Feminine": "Fem", "Neuter": "Neut",
    "1.0": "1", "2.0": "2", "3.0": "3",
}


def _norm_tag(value):
    value = (value or "").strip()
    if value in ("", "NA", "nan"):
        return EMPTY
    return TAG_MAP.get(value, value)


def _clean_meaning(text):
    text = (text or "").strip()
    if text in ("", "nan") or text.startswith("No Latin section"):
        return None
    # Glosses are followed by dated citations, e.g. "from, away from c. 52 BCE , Julius Caesar ..."
    text = re.split(r"\s(?:c\.\s)?\d{3,4}\s*(?:BCE|CE)?\s*,|\s―\s", text)[0]
    return text[:160].strip(" ,;:") or None


def load_rows(data_dir=DATA_DIR):
    """Merge wiki_latin_data_v1-3 into one de-duplicated list of dicts."""
    csv.field_size_limit(10**9)
    meanings = {}
    with open(data_dir / "wiki_latin_data_v3.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = _clean_meaning(r["Meaning"])
            if m:
                meanings[(r["Latin Word"], r["Lemma"])] = m

    rows, seen = [], set()
    for version in (1, 2, 3):
        with open(data_dir / f"wiki_latin_data_v{version}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                word = r["Cleaned Latin Word"] if version == 1 else r["Latin Word"]
                word, lemma = word.strip().lstrip("-"), r["Lemma"].strip()
                if not word or not lemma or word.startswith("#"):
                    continue
                tags = {feat: _norm_tag(r[feat]) for feat in FEATURES}
                key = (word, lemma, *tags.values())
                if key in seen:
                    continue
                seen.add(key)
                meaning = meanings.get((r["Latin Word"], r["Lemma"])) or meanings.get((word, lemma))
                rows.append({"word": word, "lemma": lemma, **tags, "meaning": meaning})
    return rows


def split_of(lemma, val_frac=0.1, test_frac=0.1):
    """Deterministic split by lemma, so test words come from unseen lemmas."""
    h = int(hashlib.md5(lemma.lower().encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"


def lemma_rule(word, lemma):
    """Edit script turning word into lemma: '<chars to strip>|<suffix to add>'."""
    w, l = word.lower(), lemma.lower()
    p = 0
    while p < min(len(w), len(l)) and w[p] == l[p]:
        p += 1
    return f"{len(w) - p}|{l[p:]}"


def apply_rule(word, rule):
    strip, suffix = rule.split("|", 1)
    strip = int(strip)
    if strip > len(word):
        return word
    lemma = word.lower()[: len(word) - strip] + suffix
    return lemma[:1].upper() + lemma[1:] if word[:1].isupper() else lemma


class LatinMultiTask(nn.Module):
    def __init__(self, encoder_path, label_sizes, gloss_dim):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_path)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({task: nn.Linear(hidden, n) for task, n in label_sizes.items()})
        self.gloss_proj = nn.Linear(hidden, gloss_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = self.dropout((hidden * mask).sum(1) / mask.sum(1).clamp(min=1))
        logits = {task: head(pooled) for task, head in self.heads.items()}
        gloss_vec = nn.functional.normalize(self.gloss_proj(pooled), dim=-1)
        return logits, gloss_vec

    def head_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}
