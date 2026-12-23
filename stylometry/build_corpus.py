"""Build the plain-text study corpus from Perseus TEI files listed in a TOML config.

Usage:  python -m stylometry.build_corpus [--config stylometry/corpus.toml] [--out corpus]
"""
import argparse
import csv
import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "perseus"
TEI = "{http://www.tei-c.org/ns/1.0}"
# Editorial material that is not the author's text: notes, section titles, and
# words the editor marks as later interpolations (<del>). Restorations (<add>) are kept.
DROP = {"note", "head", "del", "bibl", "ref", "figure"}
EDITORIAL_MARKS = re.compile(r"[\[\]<>†*]")


def local(tag):
    return tag.split("}", 1)[-1]


def fetch(source, path):
    cached = CACHE / source["commit"] / path
    if not cached.exists():
        url = f"https://raw.githubusercontent.com/PerseusDL/canonical-latinLit/{source['commit']}/data/{path}"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(response.content)
    return cached


CHAPTER_MARK = "\x00"


def text_of(el):
    """Text of `el` without editorial material; chapter milestones become CHAPTER_MARK + number + CHAPTER_MARK."""
    parts = [el.text or ""]
    for child in el:
        tag = local(child.tag)
        if tag == "milestone" and child.get("unit") == "chapter":
            parts.append(f"{CHAPTER_MARK}{child.get('n')}{CHAPTER_MARK}")
        elif tag not in DROP:
            parts.append(text_of(child))
        parts.append(child.tail or "")
    return "".join(parts)


def clean(text):
    text = EDITORIAL_MARKS.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.;:?!])", r"\1", text)


def editor_of(root):
    for ed in root.iter(f"{TEI}editor"):
        if ed.get("role") not in ("translator",) and (ed.text or "").strip():
            return " ".join(ed.text.split())
    return ""


def chapters(path, books=None):
    """(reference, text) for each chapter, e.g. ("7.12", "..."), skipping books not in `books`."""
    root = ET.parse(path).getroot()
    title = root.find(f".//{TEI}titleStmt/{TEI}title")
    work = " ".join(title.text.split()) if title is not None and title.text else ""
    edition = root.find(f".//{TEI}body/{TEI}div[@type='edition']")
    out = []

    def walk(div, book):
        for child in div.findall(f"{TEI}div"):
            subtype = child.get("subtype")
            if subtype == "book":
                if books is None or child.get("n") in books:
                    walk(child, child.get("n"))
            elif subtype == "chapter":
                # Some editions mark later chapters with milestones inside one chapter div.
                pieces = text_of(child).split(CHAPTER_MARK)
                numbered = [(child.get("n"), pieces[0])] + list(zip(pieces[1::2], pieces[2::2]))
                for n, raw in numbered:
                    text = clean(raw)
                    if text:
                        out.append((f"{book}.{n}" if book else n, text))
            else:
                walk(child, book)

    walk(edition, None)
    return work, editor_of(root), out


def word_count(text):
    return len(re.findall(r"[^\W\d_]+", text))


def build(config_path, out_dir):
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    source = config["source"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for entry in config["text"]:
        rows, editors, digests = [], [], []
        for path in entry["files"]:
            local_file = fetch(source, path)
            digests.append(hashlib.sha256(local_file.read_bytes()).hexdigest()[:16])
            work, editor, chs = chapters(local_file, set(entry["books"]) if "books" in entry else None)
            prefix = f"{work} " if len(entry["files"]) > 1 else ""
            rows += [(prefix + ref, text) for ref, text in chs]
            if editor and editor not in editors:
                editors.append(editor)
        with open(out_dir / f"{entry['id']}.tsv", "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["ref", "text"])
            writer.writerows(rows)
        words = sum(word_count(text) for _, text in rows)
        manifest.append({
            "id": entry["id"], "author": entry["author"], "role": entry["role"], "title": entry["title"],
            "books": ",".join(entry.get("books", [])) or "all", "chapters": len(rows), "words": words,
            "editor": "; ".join(editors),
            "source": f"{source['repository']}/tree/{source['commit']}/data",
            "files": " ".join(entry["files"]), "sha256_16": " ".join(digests),
        })
        print(f"{entry['id']:22s} {entry['role']:9s} {len(rows):5d} chapters {words:7d} words  ({'; '.join(editors)})")
    with open(out_dir / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"wrote {len(manifest)} texts to {out_dir.name}/")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=ROOT / "stylometry" / "corpus.toml")
    p.add_argument("--out", default=ROOT / "corpus")
    args = p.parse_args()
    build(args.config, args.out)
