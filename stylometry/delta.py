"""Burrows' Delta authorship analysis of the study corpus.

Usage:  python -m stylometry.delta [--config stylometry/corpus.toml] [--corpus corpus] [--out results]

Texts are cut into equal word chunks. Known and control texts form author profiles; each chunk is assigned to
the author whose profile is nearest by Delta. Validation holds out each chunk (and, for authors with two or
more works, each whole work) before attributing it; the disputed texts are then attributed against all profiles.
"""
import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
TOKEN = re.compile(r"[^\W\d_]+|[^\w\s]")
SENTENCE_END = {".", "?", "!", ";", ":"}
REFERENCE_ROLES = {"known", "control"}


def normalize(word):
    """Lowercase, no macrons, u/v and i/j merged, so editions' spelling conventions don't count as style."""
    word = "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    return word.lower().replace("v", "u").replace("j", "i")


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def form_tokens(corpus, manifest):
    """Word forms per text, without proper names (types usually capitalized mid-sentence)."""
    texts, capitalized, seen = {}, Counter(), Counter()
    for entry in manifest:
        tokens = []
        for row in read_tsv(corpus / f"{entry['id']}.tsv"):
            sentence_start = True
            for tok in TOKEN.findall(row["text"]):
                if not tok[0].isalpha():
                    sentence_start = tok in SENTENCE_END
                    continue
                word = normalize(tok)
                tokens.append((row["ref"], word))
                if not sentence_start:
                    seen[word] += 1
                    capitalized[word] += tok[0].isupper()
                sentence_start = False
        texts[entry["id"]] = tokens
    names = {w for w in seen if capitalized[w] > seen[w] / 2}
    return {tid: [t for t in toks if t[1] not in names] for tid, toks in texts.items()}


def lemma_tokens(corpus, manifest):
    """Lemmas per text from the tagged corpus, without proper nouns, punctuation, and numerals."""
    texts = {}
    for entry in manifest:
        rows = read_tsv(corpus / "tagged" / f"{entry['id']}.tsv")
        texts[entry["id"]] = [(r["ref"], normalize(r["lemma"])) for r in rows
                              if r["token"][0].isalpha() and r["pos"] != "PROPN"]
    return texts


def make_chunks(texts, manifest, size):
    """Consecutive chunks of `size` words; a final partial chunk is dropped."""
    chunks = []
    for entry in manifest:
        toks = texts[entry["id"]]
        for k in range(len(toks) // size):
            part = toks[k * size:(k + 1) * size]
            chunks.append({"text": entry["id"], "author": entry["author"], "role": entry["role"], "index": k,
                           "refs": f"{part[0][0]}-{part[-1][0]}", "counts": Counter(w for _, w in part)})
    return chunks


class Delta:
    """Feature list, z-score statistics, and author centroids learned from a set of reference chunks."""

    def __init__(self, chunks, mfw):
        total = Counter()
        for c in chunks:
            total.update(c["counts"])
        self.features = [w for w, _ in total.most_common(mfw)]
        z = self._freqs(chunks)
        self.mean, self.std = z.mean(0), z.std(0) + 1e-9
        z = (z - self.mean) / self.std
        self.authors = sorted({c["author"] for c in chunks})
        self.centroids = np.stack([z[[c["author"] == a for c in chunks]].mean(0) for a in self.authors])

    def _freqs(self, chunks):
        return np.array([[c["counts"][w] / sum(c["counts"].values()) for w in self.features] for c in chunks])

    def z(self, chunks):
        return (self._freqs(chunks) - self.mean) / self.std

    def distances(self, chunks, centroids=None):
        """(chunks, authors) array of Delta: mean absolute z-score difference from each author centroid."""
        centroids = self.centroids if centroids is None else centroids
        return np.abs(self.z(chunks)[:, None, :] - centroids[None]).mean(-1)


def balanced_votes(train, test, mfw, draws=500, seed=0):
    """Share of draws in which each author is nearest to `test` (by mean Delta over its chunks) when every
    author's centroid is the mean of the same number of randomly drawn chunks: the smallest author's count.
    Removes the advantage of authors with many chunks, whose centroids are less noisy."""
    model = Delta(train, mfw)
    z_train = model.z(train)
    groups = [np.flatnonzero([c["author"] == a for c in train]) for a in model.authors]
    size = min(len(g) for g in groups)
    rng = np.random.default_rng(seed)
    votes = Counter()
    for _ in range(draws):
        centroids = np.stack([z_train[rng.choice(g, size, replace=False)].mean(0) for g in groups])
        votes[model.authors[model.distances(test, centroids).mean(0).argmin()]] += 1
    return {a: votes[a] / draws for a in model.authors}, size


def validate(chunks, mfw):
    """(test, chunk, predicted author, Delta to true author, Delta to predicted) for held-out reference chunks."""
    reference = [c for c in chunks if c["role"] in REFERENCE_ROLES]
    rows = []
    for i, held in enumerate(reference):
        model = Delta(reference[:i] + reference[i + 1:], mfw)
        d = model.distances([held])[0]
        rows.append(("leave-one-chunk-out", held, model.authors[d.argmin()], d[model.authors.index(held["author"])],
                     d.min()))
    for text in works_with_siblings(reference):
        held = [c for c in reference if c["text"] == text]
        model = Delta([c for c in reference if c["text"] != text], mfw)
        for c, d in zip(held, model.distances(held)):
            rows.append(("leave-one-work-out", c, model.authors[d.argmin()], d[model.authors.index(c["author"])],
                         d.min()))
    return rows


def works_with_siblings(reference):
    """Reference texts whose author has at least one other reference text."""
    works = defaultdict(set)
    for c in reference:
        works[c["author"]].add(c["text"])
    return sorted({c["text"] for c in reference if len(works[c["author"]]) > 1})


def run(config_path, corpus, out):
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    settings = config["analysis"]
    with open(corpus / "manifest.csv", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    out.mkdir(parents=True, exist_ok=True)
    validation_rows, attribution_rows, balanced_rows, summary = [], [], [], []

    for feature in settings["features"]:
        if feature == "lemma" and not (corpus / "tagged").exists():
            print("skipping lemma features: corpus/tagged/ not found (run python -m stylometry.tag_corpus)")
            continue
        texts = form_tokens(corpus, manifest) if feature == "form" else lemma_tokens(corpus, manifest)
        for size in settings["chunk_words"]:
            chunks = make_chunks(texts, manifest, size)
            reference = [c for c in chunks if c["role"] in REFERENCE_ROLES]
            disputed = [c for c in chunks if c["role"] == "disputed"]
            for mfw in settings["mfw"]:
                default = size == settings["default_chunk_words"] and mfw == settings["default_mfw"]
                setting = {"feature": feature, "chunk_words": size, "mfw": mfw}
                for test, c, predicted, d_true, d_pred in validate(chunks, mfw):
                    validation_rows.append({**setting, "test": test, "text": c["text"], "chunk": c["index"],
                                            "refs": c["refs"], "author": c["author"], "predicted": predicted,
                                            "delta_true": round(float(d_true), 4),
                                            "delta_predicted": round(float(d_pred), 4)})
                model = Delta(reference, mfw)
                for c, d in zip(disputed, model.distances(disputed)):
                    attribution_rows.append({**setting, "text": c["text"], "chunk": c["index"], "refs": c["refs"],
                                             **{f"delta_{a}": round(float(v), 4) for a, v in zip(model.authors, d)},
                                             "nearest": model.authors[d.argmin()]})
                balanced = {}
                if default:
                    for text in works_with_siblings(reference):
                        train = [c for c in reference if c["text"] != text]
                        balanced[text] = balanced_votes(train, [c for c in reference if c["text"] == text], mfw)
                for text in dict.fromkeys(c["text"] for c in disputed):
                    balanced[text] = balanced_votes(reference, [c for c in disputed if c["text"] == text], mfw)
                    balanced_rows.append({**setting, "text": text, "profile_chunks": balanced[text][1],
                                          **{f"share_{a}": s for a, s in balanced[text][0].items()}})
                if default:
                    summary.append((setting, model, chunks, balanced))

    write_csv(out / "validation.csv", validation_rows)
    write_csv(out / "attribution.csv", attribution_rows)
    write_csv(out / "attribution_balanced.csv", balanced_rows)
    report = make_report(settings, validation_rows, attribution_rows, balanced_rows, summary)
    (out / "summary.md").write_text(report, encoding="utf-8")
    for setting, model, chunks, _ in summary:
        plot(model, chunks, setting, out / f"delta_{setting['feature']}.png")
    print(report)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def accuracy(rows):
    return sum(r["author"] == r["predicted"] for r in rows), len(rows)


def make_report(settings, validation_rows, attribution_rows, balanced_rows, summary):
    lines = ["# Burrows' Delta results", ""]
    for setting, model, _, balanced in summary:
        f, size, mfw = setting["feature"], setting["chunk_words"], setting["mfw"]
        same = lambda r: r["feature"] == f and r["chunk_words"] == size and r["mfw"] == mfw  # noqa: E731
        lines += [f"## Features: {f}s, {size}-word chunks, {mfw} most frequent words", "",
                  "### Validation on texts of known authorship", "",
                  "| Test | Author | Correct | Accuracy |", "|---|---|---|---|"]
        for test in ("leave-one-chunk-out", "leave-one-work-out"):
            rows = [r for r in validation_rows if same(r) and r["test"] == test]
            for author in model.authors + ["all"]:
                sub = [r for r in rows if author in ("all", r["author"])]
                if sub:
                    k, n = accuracy(sub)
                    lines.append(f"| {test} | {author} | {k}/{n} | {k / n:.0%} |")
        lines += ["", f"Chance level with {len(model.authors)} authors is {1 / len(model.authors):.0%}.", "",
                  "### Held-out chunks: true author (rows) vs. predicted (columns)", "",
                  "| | " + " | ".join(model.authors) + " |", "|---" * (len(model.authors) + 1) + "|"]
        rows = [r for r in validation_rows if same(r) and r["test"] == "leave-one-chunk-out"]
        for a in model.authors:
            lines.append(f"| {a} | " + " | ".join(
                str(sum(r["author"] == a and r["predicted"] == p for r in rows)) for p in model.authors) + " |")
        lines += ["", "### Disputed texts", "",
                  "| Text | Chunks | Nearest author (chunk votes) | " + " | ".join(f"Mean Delta: {a}" for a in model.authors)
                  + " |", "|---" * (len(model.authors) + 3) + "|"]
        rows = [r for r in attribution_rows if same(r)]
        for text in dict.fromkeys(r["text"] for r in rows):
            sub = [r for r in rows if r["text"] == text]
            votes = Counter(r["nearest"] for r in sub)
            means = [np.mean([r[f"delta_{a}"] for r in sub]) for a in model.authors]
            best = int(np.argmin(means))
            lines.append(f"| {text} | {len(sub)} | " + ", ".join(f"{a} {n}" for a, n in votes.most_common()) + " | "
                         + " | ".join(f"**{m:.3f}**" if i == best else f"{m:.3f}" for i, m in enumerate(means)) + " |")

        size_used = next(iter(balanced.values()))[1]
        lines += ["", "### Balanced profiles", "",
                  f"Each author's profile is the mean of {size_used} randomly drawn chunks (the smallest author's "
                  "count), redrawn 500 times; cells are the share of draws in which that author is nearest. "
                  "Known works are held out of their author's profile.", "",
                  "| Text | " + " | ".join(model.authors) + " |", "|---" * (len(model.authors) + 1) + "|"]
        for text, (shares, _) in balanced.items():
            lines.append(f"| {text} | " + " | ".join(f"{shares[a]:.0%}" for a in model.authors) + " |")

        known = [r["delta_true"] for r in validation_rows if same(r) and r["test"] == "leave-one-work-out"]
        lines += ["", "### Is the nearest author close enough?", "",
                  "Delta always names the nearest candidate, even if the true author is not among them. For "
                  "comparison: chunks of a known work, held out of the profile, sit this far from their own author.",
                  ""]
        if known:
            lines += [f"- Known work, own author (leave-one-work-out): median {np.median(known):.3f}, "
                      f"95th percentile {np.percentile(known, 95):.3f}, maximum {max(known):.3f}"]
            for text in dict.fromkeys(r["text"] for r in rows):
                nearest = [min(r[f"delta_{a}"] for a in model.authors) for r in rows if r["text"] == text]
                beyond = sum(d > np.percentile(known, 95) for d in nearest)
                lines.append(f"- {text}, nearest author: median {np.median(nearest):.3f}; {beyond} of "
                             f"{len(nearest)} chunks beyond the known 95th percentile")
        lines.append("")

    disputed_texts = list(dict.fromkeys(r["text"] for r in attribution_rows))
    lines += ["## Robustness across settings", "",
              "Leave-one-chunk-out accuracy, and each disputed text's nearest author by mean Delta, for every setting. "
              "In each disputed-text cell, the first name uses all chunks per author; the second uses balanced "
              "profiles (with the share of draws).",
              "", "| Features | Chunk words | MFW | Accuracy | Hirtius-chunk accuracy | "
              + " | ".join(disputed_texts) + " |", "|---" * (5 + len(disputed_texts)) + "|"]
    settings_seen = dict.fromkeys((r["feature"], r["chunk_words"], r["mfw"]) for r in attribution_rows)
    for f, size, mfw in settings_seen:
        same = lambda r: r["feature"] == f and r["chunk_words"] == size and r["mfw"] == mfw  # noqa: E731
        rows = [r for r in validation_rows if same(r) and r["test"] == "leave-one-chunk-out"]
        k, n = accuracy(rows)
        kh, nh = accuracy([r for r in rows if r["author"] == "Hirtius"])
        cells = []
        for text in disputed_texts:
            sub = [r for r in attribution_rows if same(r) and r["text"] == text]
            authors = [key[len("delta_"):] for key in sub[0] if key.startswith("delta_")]
            means = {a: np.mean([r[f"delta_{a}"] for r in sub]) for a in authors}
            shares = next({a: r[f"share_{a}"] for a in authors} for r in balanced_rows if same(r) and r["text"] == text)
            top = max(shares, key=shares.get)
            cells.append(f"{min(means, key=means.get)} / {top} {shares[top]:.0%}")
        lines.append(f"| {f} | {size} | {mfw} | {k / n:.0%} | {kh}/{nh} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot(model, chunks, setting, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    texts = list(dict.fromkeys(c["text"] for c in chunks))
    d = model.distances(chunks)
    grid = np.array([d[[c["text"] == t for c in chunks]].mean(0) for t in texts])
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(texts) + 1.5))
    image = ax.imshow(grid, cmap="Greys_r", aspect="auto")
    ax.set_xticks(range(len(model.authors)), model.authors)
    ax.set_yticks(range(len(texts)), texts)
    for i in range(len(texts)):
        for j in range(len(model.authors)):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                    color="white" if grid[i, j] < grid.mean() else "black", fontsize=9)
    ax.set_title(f"Mean Delta to each author profile\n({setting['feature']}s, {setting['chunk_words']}-word chunks, "
                 f"{setting['mfw']} MFW; lower = closer)\nKnown texts are included in their own author's profile",
                 fontsize=10)
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=ROOT / "stylometry" / "corpus.toml")
    p.add_argument("--corpus", default=ROOT / "corpus", type=Path)
    p.add_argument("--out", default=ROOT / "results", type=Path)
    args = p.parse_args()
    run(args.config, args.corpus, args.out)
