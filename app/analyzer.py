import re
import unicodedata
from itertools import product

import torch

from latin_tagger import EMPTY, FEATURES, UD_DIR, apply_rule, load_wiktionary, norm_lemma
from predict import load

ERAS = ("classical", "late", "medieval")
MAX_WORDS_PER_CHUNK = 100
TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]")
SENTENCE_END = {".", "?", "!", ";"}

# Spelling variants to undo, tried one at a time; a variant is only used if it is a known Latin form.
ERA_RULES = {
    "classical": [],
    "late": [("e", "ae"), ("e", "oe"), ("ch", "h")],
    "medieval": [("e", "ae"), ("e", "oe"), ("ch", "h"), ("ci", "ti"), ("y", "i"), ("mpn", "mn")],
}

NOMINAL_POS = {"NOUN", "PROPN", "ADJ", "DET", "PRON", "NUM"}
NOMINAL_FEATS = ["Case", "Number", "Gender"]
VERBAL_FEATS = ["Person", "Number", "Tense", "Voice", "Mood"]
READING_NAMES = {
    "Nom": "nominative", "Gen": "genitive", "Dat": "dative", "Acc": "accusative", "Abl": "ablative",
    "Voc": "vocative", "Loc": "locative", "Sing": "singular", "Plur": "plural",
    "Masc": "masculine", "Fem": "feminine", "Neut": "neuter", "Fem,Masc": "masculine/feminine",
    "Masc,Neut": "masculine/neuter", "Fem,Neut": "feminine/neuter",
    "1": "1st person", "2": "2nd person", "3": "3rd person",
    "Pres": "present", "Past": "past", "Fut": "future", "Pqp": "pluperfect", "Imp": "imperative",
    "Act": "active", "Pass": "passive", "Ind": "indicative", "Sub": "subjunctive",
    "Inf": "infinitive", "Part": "participle", "Ger": "gerund", "Gdv": "gerundive", "Sup": "supine",
}


def _strip_macrons(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def _known_forms():
    forms = set()
    for row in load_wiktionary():
        forms.add(norm_lemma(row["words"][0]))
        forms.add(norm_lemma(row["tags"][0]["lemma"]))
    for path in UD_DIR.glob("*.conllu") if UD_DIR.exists() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) == 10 and cols[0].isdigit():
                forms.add(norm_lemma(cols[1]))
                forms.add(norm_lemma(cols[2]))
    return forms


class Analyzer:
    def __init__(self, model_dir):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tokenizer, self.meta, self.gloss_bank = load(model_dir, self.device)
        self.labels = self.meta["labels"]
        self.known = _known_forms()

    def normalize(self, word, era):
        """Classical spelling for a Late/Medieval form, or None if no known form is found."""
        key = norm_lemma(word)
        if era == "classical" or key in self.known:
            return None
        for old, new in ERA_RULES[era]:
            for m in re.finditer(old, key):
                candidate = key[: m.start()] + new + key[m.end():]
                if old == "e" and key[max(0, m.start() - 1): m.start() + 1] in ("ae", "oe"):
                    continue
                if old == "ci" and not re.match(r"[aeiou]", key[m.end(): m.end() + 1]):
                    continue
                if candidate in self.known:
                    return candidate
        return None

    def analyze(self, text, era="classical"):
        tokens = [{"text": m.group(), "start": m.start(), "end": m.end()} for m in TOKEN.finditer(text)]
        sentences, current = [], []
        for tok in tokens:
            current.append(tok)
            if tok["text"] in SENTENCE_END or len(current) >= MAX_WORDS_PER_CHUNK:
                sentences.append(current)
                current = []
        if current:
            sentences.append(current)

        for sent in sentences:
            for tok in sent:
                tok["is_word"] = bool(re.match(r"[^\W\d_]", tok["text"]))
                tok["normalized"] = self.normalize(tok["text"], era) if tok["is_word"] else None
                tok["model_input"] = _strip_macrons(tok["normalized"] or tok["text"]).replace("j", "i").replace("J", "I")
        self._tag(sentences)
        self._add_meanings([t for s in sentences for t in s if t["is_word"]])
        return {
            "era": era,
            "sentences": [[{k: v for k, v in t.items() if k != "model_input"} for t in s] for s in sentences],
        }

    @torch.no_grad()
    def _tag(self, sentences):
        if not sentences:
            return
        enc = self.tokenizer([[t["model_input"] for t in s] for s in sentences], is_split_into_words=True,
                             truncation=True, max_length=256, padding=True, return_tensors="pt")
        word_index = torch.tensor([[-1 if w is None else w for w in enc.word_ids(i)] for i in range(len(sentences))])
        logits, _ = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device),
                               word_index.to(self.device))
        probs = {task: l.float().softmax(-1).cpu() for task, l in logits.items()}
        for i, sent in enumerate(sentences):
            for j, tok in enumerate(sent):
                if j < probs["POS"].shape[1]:
                    self._describe(tok, {task: p[i, j] for task, p in probs.items()})

    def _describe(self, tok, probs):
        dist = {}
        for feat in FEATURES:
            top = probs[feat].topk(min(3, len(self.labels[feat])))
            dist[feat] = [(self.labels[feat][k], v) for v, k in zip(top.values.tolist(), top.indices.tolist())]
        pos = dist["POS"][0][0]
        tok["pos"] = pos
        tok["pos_confidence"] = round(dist["POS"][0][1], 3)
        tok["tags"] = {f: {"value": d[0][0], "confidence": round(d[0][1], 3)}
                       for f, d in dist.items() if f != "POS" and d[0][0] != EMPTY}

        lemmas = {}
        top = probs["lemma_rule"].topk(5)
        for p, k in zip(top.values.tolist(), top.indices.tolist()):
            lemma = apply_rule(tok["model_input"], self.labels["lemma_rule"][k])
            if pos == "PROPN":
                lemma = lemma[:1].upper() + lemma[1:]
            lemmas[lemma] = lemmas.get(lemma, 0) + p
        ranked = sorted(lemmas.items(), key=lambda kv: -kv[1])
        tok["lemma"] = ranked[0][0]
        tok["lemma_confidence"] = round(ranked[0][1], 3)
        tok["lemma_alternatives"] = [{"lemma": l, "confidence": round(p, 3)} for l, p in ranked[1:3] if p >= 0.05]
        tok["readings"] = self._readings(pos, dist) if tok["is_word"] else []

    @staticmethod
    def _readings(pos, dist):
        """Most likely combined analyses, treating the feature heads as independent."""
        mood = dist["Mood"][0][0]
        if pos in NOMINAL_POS or mood in ("Part", "Gdv", "Ger"):
            feats = NOMINAL_FEATS + (["Tense", "Voice"] if mood in ("Part", "Gdv") else [])
        elif pos in ("VERB", "AUX"):
            feats = VERBAL_FEATS
        else:
            return []
        options = [dist[f] for f in feats]
        readings = []
        for combo in product(*options):
            p = 1.0
            for _, v in combo:
                p *= v
            values = [value for value, _ in combo if value != EMPTY]
            if values:
                readings.append((p, values))
        merged = {}
        for p, values in readings:
            label = " ".join(READING_NAMES.get(v, v) for v in values)
            merged[label] = merged.get(label, 0) + p
        if mood in ("Part", "Gdv", "Ger"):
            merged = {f"{label} {READING_NAMES[mood]}": p for label, p in merged.items()}
        ranked = sorted(merged.items(), key=lambda kv: -kv[1])[:3]
        return [{"label": label, "confidence": round(p, 3)} for label, p in ranked if p >= 0.02]

    @torch.no_grad()
    def _add_meanings(self, words):
        missing = []
        for tok in words:
            gloss = self.meta["gloss_dictionary"].get(norm_lemma(tok.get("lemma", "")))
            if gloss:
                tok["meaning"], tok["meaning_source"] = gloss, "dictionary"
            else:
                missing.append(tok)
        if not missing:
            return
        enc = self.tokenizer([[t["model_input"]] for t in missing], is_split_into_words=True,
                             padding=True, return_tensors="pt")
        word_index = torch.tensor([[-1 if w is None else w for w in enc.word_ids(i)] for i in range(len(missing))])
        _, vecs = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device),
                             word_index.to(self.device))
        best = (vecs.float() @ self.gloss_bank.float().T).argmax(-1).tolist()
        for tok, k in zip(missing, best):
            tok["meaning"], tok["meaning_source"] = self.meta["glosses"][k], "model"
