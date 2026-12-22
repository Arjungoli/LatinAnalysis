import csv
import hashlib
import math
import re
import unicodedata
from pathlib import Path

import requests
import torch
from torch import nn
from transformers import AutoModel

DATA_DIR = Path(__file__).resolve().parent
UD_DIR = DATA_DIR / "data" / "ud"
FEATURES = ["POS", "Tense", "Voice", "Mood", "Number", "Person", "Case", "Gender"]
EMPTY = "_"

# Universal Dependencies Latin treebanks: (GitHub repo, file prefix, splits it ships)
TREEBANKS = {
    "perseus": ("UD_Latin-Perseus", "la_perseus", ("train", "test")),
    "proiel": ("UD_Latin-PROIEL", "la_proiel", ("train", "dev", "test")),
    "ittb": ("UD_Latin-ITTB", "la_ittb", ("train", "dev", "test")),
}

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
# Wiktionary data stores non-finite verb forms under Mood; do the same for UD's VerbForm.
NONFINITE = {"Inf", "Ger", "Gdv", "Part", "Sup", "Conv"}

MACRON = re.compile(r"[āēīōūȳĀĒĪŌŪȲ]")
GLOSS_STOP = re.compile(
    r"\s(?:Synonyms?|Antonyms?|Holonyms?|Meronyms?|Hypernyms?|Hyponyms?|Coordinate terms?|See also):"
    r"|\s(?:c\.\s*)?\d{1,4}(?:\s*[-–]\s*\d{1,4})?(?:st|nd|rd|th)?\s*"
    r"(?i:century|BCE|CE|BC|AD|B\.C\.E\.|C\.E\.|B\.C\.|A\.D\.)(?![a-z])"
    r"|\s\d{1,4}\s*[-–]\s*\d{1,4}\b|\s\d{3,4}\b|\s―\s"
    r"|\s\.(?=\s|$)"  # a free-standing " . " ends the gloss; what follows is a usage example
)
# "Gaius Julius Caesar, de Bello Gallico VII, 28: ..." -- matched from the author's last name on.
CITATION = re.compile(r"\s[A-Z][a-z]+\s?,\s(?:[a-z]+\s)?[A-Z][a-z]+\s(?:[A-Z][a-z]+\s)+(?:[IVXLC]+|\d+)\b")


def norm_lemma(text):
    """Spelling-insensitive key: lowercase, no macrons, u/v and i/j merged."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.replace("v", "u").replace("j", "i")


def clean_meaning(text):
    """First English gloss of a Wiktionary entry, without citations or Latin examples."""
    text = (text or "").strip()
    if text in ("", "nan") or text.startswith("No Latin section"):
        return None
    text = GLOSS_STOP.split(text, maxsplit=1)[0]
    cited = CITATION.search(text)
    tokens = (text[: cited.start()] if cited else text).split()
    if cited:
        # Drop the rest of the author's name ("... copper rust Seneca the").
        while (len(tokens) > 1 and re.fullmatch(r"[A-Z][a-z]+|the", tokens[-1])
               and tokens[-2] not in ("by", "or", "and", "of", "to", "English")):
            tokens.pop()
    for i, tok in enumerate(tokens):
        if MACRON.search(tok):
            # Latin example sentence starts here; also drop its capitalized first word.
            tokens = tokens[:i]
            while len(tokens) > 1 and re.fullmatch(r"[A-Z][a-z]+", tokens[-1]):
                tokens.pop()
            break
    text = " ".join(tokens)
    text = re.sub(r"\s+([,;:).])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = text[:160].strip(" ,;:")
    # Stubs like "inflection of" / "Diminutive of" lost the word they point to.
    if not text or text.endswith(" of") or text.lower() == "of":
        return None
    return text


def load_wiktionary(data_dir=DATA_DIR):
    """Merge wiki_latin_data_v1-3 into one de-duplicated list of single-word examples."""
    csv.field_size_limit(10**9)
    meanings = {}
    with open(data_dir / "wiki_latin_data_v3.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = clean_meaning(r["Meaning"])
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
                rows.append({
                    "source": "wiktionary",
                    "split": split_of(lemma),
                    "words": [word],
                    "tags": [{"lemma": lemma, **tags}],
                    "meaning": meaning,
                })
    return rows


def _norm_tag(value):
    value = (value or "").strip()
    if value in ("", "NA", "nan"):
        return EMPTY
    return TAG_MAP.get(value, value)


def split_of(lemma, val_frac=0.1, test_frac=0.1):
    """Deterministic split by lemma, so test words come from unseen lemmas."""
    h = int(hashlib.md5(lemma.lower().encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"


def _ud_path(name, split):
    repo, prefix, _ = TREEBANKS[name]
    path = UD_DIR / f"{prefix}-ud-{split}.conllu"
    if not path.exists():
        UD_DIR.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/UniversalDependencies/{repo}/master/{path.name}"
        print("downloading", url)
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def load_treebank(name):
    """Sentences from a UD Latin treebank, using its official train/dev/test splits."""
    sentences = []
    for split in TREEBANKS[name][2]:
        words, tags = [], []
        for line in _ud_path(name, split).read_text(encoding="utf-8").splitlines() + [""]:
            if not line.strip():
                if words:
                    sentences.append({"source": name, "split": "val" if split == "dev" else split,
                                      "words": words, "tags": tags, "meaning": None})
                words, tags = [], []
                continue
            cols = line.split("\t")
            if line.startswith("#") or len(cols) != 10 or not cols[0].isdigit():
                continue
            form, lemma, upos, feats = cols[1], cols[2], cols[3], cols[5]
            feats = dict(f.split("=", 1) for f in feats.split("|") if "=" in f)
            lemma = re.sub(r"[#\d]+$", "", lemma) or lemma
            mood = feats.get("Mood") or (feats.get("VerbForm") if feats.get("VerbForm") in NONFINITE else None)
            words.append(form)
            tags.append({
                "lemma": lemma, "POS": upos, "Mood": mood or EMPTY,
                **{f: feats.get(f, EMPTY) for f in FEATURES if f not in ("POS", "Mood")},
            })
    return sentences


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
        return word.lower()
    return word.lower()[: len(word) - strip] + suffix


def build_gloss_dictionary(wiki_rows):
    """Normalized lemma -> gloss, preferring the entry whose headword is the lemma itself."""
    best = {}
    for r in wiki_rows:
        lemma = r["tags"][0]["lemma"]
        if r["meaning"]:
            key = norm_lemma(lemma)
            is_headword = norm_lemma(r["words"][0]) == key
            if key not in best or (is_headword and not best[key][1]):
                best[key] = (r["meaning"], is_headword)
    return {k: v[0] for k, v in best.items()}


def tokenize_words(text):
    return re.findall(r"\w+|[^\w\s]", text)


class LatinMultiTask(nn.Module):
    """Latin BERT with per-word heads (mean of each word's subword vectors)."""

    def __init__(self, encoder_path, label_sizes, gloss_dim):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_path)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({task: nn.Linear(hidden, n) for task, n in label_sizes.items()})
        self.gloss_proj = nn.Linear(hidden, gloss_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, input_ids, attention_mask, word_index):
        """word_index: (batch, tokens) word number of each subword, -1 for [CLS]/[SEP]/padding."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        n_words = int(word_index.max().item()) + 1
        pool = (word_index.unsqueeze(1) == torch.arange(n_words, device=word_index.device)[None, :, None])
        pool = pool.to(hidden.dtype)
        word_vecs = self.dropout(pool @ hidden / pool.sum(-1, keepdim=True).clamp(min=1))
        logits = {task: head(word_vecs) for task, head in self.heads.items()}
        gloss_vec = nn.functional.normalize(self.gloss_proj(word_vecs[:, 0]), dim=-1)
        return logits, gloss_vec

    def head_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}
