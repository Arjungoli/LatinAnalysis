"use strict";

const API = window.LATIN_API || "";
const MAX_LINK_CHARS = 1500;
const UNCERTAIN_BELOW = 0.6;

const POS_NAMES = {
  NOUN: "noun", PROPN: "proper noun", ADJ: "adjective", VERB: "verb", AUX: "auxiliary verb",
  ADV: "adverb", ADP: "preposition", CCONJ: "conjunction", SCONJ: "subordinating conjunction",
  PRON: "pronoun", DET: "determiner", NUM: "numeral", PART: "particle", INTJ: "interjection",
  PUNCT: "punctuation", X: "other", _: "unknown",
};
const FEATURE_ORDER = ["Case", "Number", "Gender", "Person", "Tense", "Mood", "Voice"];
const VALUE_NAMES = {
  Nom: "nominative", Gen: "genitive", Dat: "dative", Acc: "accusative", Abl: "ablative",
  Voc: "vocative", Loc: "locative", Sing: "singular", Plur: "plural",
  Masc: "masculine", Fem: "feminine", Neut: "neuter", "Fem,Masc": "masculine/feminine",
  "Masc,Neut": "masculine/neuter", "Fem,Neut": "feminine/neuter",
  1: "first", 2: "second", 3: "third",
  Pres: "present", Past: "past", Fut: "future", Pqp: "pluperfect",
  Imp: "imperative", Ind: "indicative", Sub: "subjunctive", Inf: "infinitive", Part: "participle",
  Ger: "gerund", Gdv: "gerundive", Sup: "supine", Act: "active", Pass: "passive",
};
const NONFINITE = new Set(["Inf", "Part", "Ger", "Gdv", "Sup"]);

const $ = (id) => document.getElementById(id);
const form = $("analyze-form");
const passage = $("passage");
const eraSelect = $("era");
const card = $("word-card");

let result = null;      // last API response
let words = [];         // flat list of word tokens, indexed by data-i
let pinned = null;      // span whose card is pinned open

// ---------- analysis ----------

async function analyze() {
  const text = passage.value.trim();
  if (!text) {
    setStatus("Enter a Latin passage first.", true);
    return;
  }
  setStatus("Analyzing\u2026");
  $("analyze-button").disabled = true;
  try {
    const response = await fetch(`${API}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, era: eraSelect.value }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `The server returned an error (${response.status}).`);
    result = { ...data, text };
    render();
    setStatus("");
    if (shareUrl()) history.replaceState(null, "", shareUrl());
  } catch (err) {
    setStatus(err.message === "Failed to fetch" ? "Could not reach the analysis server." : err.message, true);
  } finally {
    $("analyze-button").disabled = false;
  }
}

function setStatus(message, isError = false) {
  const el = $("status");
  el.textContent = message;
  el.classList.toggle("error", isError);
}

// ---------- rendering ----------

function render() {
  hideCard(true);
  const reading = $("reading");
  reading.replaceChildren();
  words = [];
  const text = result.text;
  let cursor = 0;
  for (const sentence of result.sentences) {
    for (const tok of sentence) {
      reading.append(text.slice(cursor, tok.start));
      if (tok.is_word) {
        const span = document.createElement("span");
        span.className = "word";
        span.textContent = text.slice(tok.start, tok.end);
        span.dataset.i = words.length;
        span.tabIndex = 0;
        if (isUncertain(tok)) span.classList.add("uncertain");
        words.push(tok);
        reading.append(span);
      } else {
        reading.append(text.slice(tok.start, tok.end));
      }
      cursor = tok.end;
    }
  }
  reading.append(text.slice(cursor));
  renderVocabulary();
  $("results").hidden = false;
}

function isUncertain(tok) {
  const top = tok.readings && tok.readings[0];
  return tok.lemma_confidence < UNCERTAIN_BELOW || (top && top.confidence < UNCERTAIN_BELOW);
}

function renderVocabulary() {
  const body = $("vocab-body");
  body.replaceChildren();
  const seen = new Set();
  words.forEach((tok, i) => {
    const key = `${tok.text.toLowerCase()}|${tok.lemma}`;
    if (seen.has(key)) return;
    seen.add(key);
    const row = document.createElement("tr");
    const headword = document.createElement("a");
    headword.textContent = tok.lemma;
    headword.href = "#";
    headword.addEventListener("click", (e) => {
      e.preventDefault();
      const span = document.querySelector(`.word[data-i="${i}"]`);
      span.scrollIntoView({ block: "center" });
      pinCard(span);
    });
    row.append(
      cell(tok.text),
      cell(headword, "headword"),
      cell(POS_NAMES[tok.pos] || tok.pos),
      cell(tok.readings[0] ? tok.readings[0].label : describeTags(tok), "analysis"),
      cell(tok.meaning || ""),
    );
    body.append(row);
  });
}

function cell(content, className) {
  const td = document.createElement("td");
  if (className) td.className = className;
  td.append(content);
  return td;
}

function describeTags(tok) {
  return FEATURE_ORDER.filter((f) => tok.tags[f]).map((f) => VALUE_NAMES[tok.tags[f].value] || tok.tags[f].value).join(" ");
}

// ---------- word card ----------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function pct(p) {
  return `${Math.round(p * 100)}%`;
}

function fillCard(tok) {
  card.replaceChildren();
  const head = el("div", "card-head");
  head.append(el("span", "card-lemma", tok.lemma), el("span", "card-pos", POS_NAMES[tok.pos] || tok.pos));
  card.append(head);

  const formLine = el("div", "card-form", `Form in text: ${tok.text}`);
  if (tok.normalized) formLine.textContent += ` \u00b7 read as ${tok.normalized}`;
  card.append(formLine);

  if (tok.meaning) {
    card.append(el("p", "card-gloss", tok.meaning));
    card.append(el("div", "card-source", tok.meaning_source === "dictionary"
      ? "Definition from Wiktionary."
      : "No dictionary entry for this headword; nearest definition suggested by the model."));
  }

  if (tok.readings.length) {
    card.append(el("div", "card-section", "Likely readings"));
    for (const r of tok.readings) {
      const row = el("div", "reading-row");
      const bar = el("div", "bar");
      const fill = el("span");
      fill.style.width = pct(r.confidence);
      bar.append(fill);
      row.append(el("span", "", r.label), bar, el("span", "pct", pct(r.confidence)));
      card.append(row);
    }
  }

  const tagRows = FEATURE_ORDER.filter((f) => tok.tags[f]);
  if (tagRows.length) {
    card.append(el("div", "card-section", "Grammar"));
    const table = el("table", "card-tags");
    for (const f of tagRows) {
      const { value, confidence } = tok.tags[f];
      const label = f === "Mood" && NONFINITE.has(value) ? "Form" : f;
      const tr = el("tr");
      tr.append(el("td", "", label), el("td", "", VALUE_NAMES[value] || value), el("td", "", pct(confidence)));
      table.append(tr);
    }
    card.append(table);
  }

  const alts = [`${tok.lemma} ${pct(tok.lemma_confidence)}`]
    .concat(tok.lemma_alternatives.map((a) => `${a.lemma} ${pct(a.confidence)}`));
  if (tok.lemma_alternatives.length) {
    card.append(el("div", "card-section", "Possible headwords"));
    card.append(el("div", "", alts.join(" \u00b7 ")));
  }
}

function showCard(span) {
  document.querySelectorAll(".word.active").forEach((w) => w.classList.remove("active"));
  span.classList.add("active");
  fillCard(words[span.dataset.i]);
  card.hidden = false;
  const rect = span.getBoundingClientRect();
  const width = card.offsetWidth;
  const left = Math.min(Math.max(8, rect.left), document.documentElement.clientWidth - width - 8);
  let top = rect.bottom + 8;
  if (top + card.offsetHeight > window.innerHeight && rect.top > card.offsetHeight + 8) {
    top = rect.top - card.offsetHeight - 8;
  }
  card.style.left = `${left + window.scrollX}px`;
  card.style.top = `${top + window.scrollY}px`;
}

function hideCard(force = false) {
  if (pinned && !force) return;
  pinned = null;
  card.hidden = true;
  document.querySelectorAll(".word.active").forEach((w) => w.classList.remove("active"));
}

function pinCard(span) {
  pinned = span;
  showCard(span);
}

const reading = $("reading");
reading.addEventListener("mouseover", (e) => {
  const span = e.target.closest(".word");
  if (span && !pinned) showCard(span);
});
reading.addEventListener("mouseout", (e) => {
  if (e.target.closest(".word") && !pinned) hideCard();
});
reading.addEventListener("click", (e) => {
  const span = e.target.closest(".word");
  if (!span) return;
  if (pinned === span) hideCard(true);
  else pinCard(span);
});
reading.addEventListener("keydown", (e) => {
  const span = e.target.closest(".word");
  if (span && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    pinCard(span);
  }
});
document.addEventListener("click", (e) => {
  if (pinned && !e.target.closest(".word, .word-card, .vocab a")) hideCard(true);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") hideCard(true);
});

// ---------- exports ----------

function download(filename, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function csvField(value) {
  const s = value === undefined || value === null ? "" : String(value);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function toCsv() {
  const header = ["sentence", "word", "read_as", "lemma", "lemma_confidence", "part_of_speech",
    ...FEATURE_ORDER.map((f) => f.toLowerCase()), "reading", "reading_confidence", "definition", "definition_source"];
  const rows = [header];
  result.sentences.forEach((sentence, s) => {
    for (const tok of sentence.filter((t) => t.is_word)) {
      const top = tok.readings[0] || {};
      rows.push([s + 1, tok.text, tok.normalized || "", tok.lemma, tok.lemma_confidence, POS_NAMES[tok.pos] || tok.pos,
        ...FEATURE_ORDER.map((f) => (tok.tags[f] ? tok.tags[f].value : "")),
        top.label || "", top.confidence ?? "", tok.meaning || "", tok.meaning_source || ""]);
    }
  });
  return "\ufeff" + rows.map((r) => r.map(csvField).join(",")).join("\r\n") + "\r\n";
}

function udFeats(tok) {
  const feats = [];
  for (const f of FEATURE_ORDER) {
    if (!tok.tags[f]) continue;
    const value = tok.tags[f].value;
    feats.push(f === "Mood" && NONFINITE.has(value) ? `VerbForm=${value}` : `${f}=${value}`);
  }
  return feats.length ? feats.sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase())).join("|") : "_";
}

function toConllu() {
  const lines = ["# generated by Latin Reader; HEAD and DEPREL are not predicted"];
  result.sentences.forEach((sentence, s) => {
    lines.push(`# sent_id = ${s + 1}`);
    lines.push(`# text = ${result.text.slice(sentence[0].start, sentence[sentence.length - 1].end).replace(/\s+/g, " ")}`);
    sentence.forEach((tok, i) => {
      const next = sentence[i + 1];
      const misc = next && next.start === tok.end ? "SpaceAfter=No" : "_";
      lines.push([i + 1, tok.text, tok.lemma || tok.text, tok.pos || "_", "_", udFeats(tok), "_", "_", "_", misc].join("\t"));
    });
    lines.push("");
  });
  return lines.join("\n") + "\n";
}

function xml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function toTei() {
  const date = new Date().toISOString().slice(0, 10);
  const sentences = result.sentences.map((sentence, s) => {
    const parts = sentence.map((tok, i) => {
      const space = i > 0 && sentence[i - 1].end < tok.start ? " " : "";
      if (!tok.is_word) return `${space}<pc>${xml(tok.text)}</pc>`;
      const feats = udFeats(tok);
      const attrs = [`lemma="${xml(tok.lemma)}"`, `pos="${xml(tok.pos)}"`];
      if (feats !== "_") attrs.push(`msd="${xml(feats)}"`);
      return `${space}<w ${attrs.join(" ")}>${xml(tok.text)}</w>`;
    });
    return `        <s n="${s + 1}">${parts.join("")}</s>`;
  });
  return `<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt><title>Latin passage with lemmata and morphology</title></titleStmt>
      <publicationStmt><p>Generated by Latin Reader on ${date}.</p></publicationStmt>
      <sourceDesc><p>User-supplied text. Spelling setting: ${xml(result.era)}.</p></sourceDesc>
    </fileDesc>
  </teiHeader>
  <text>
    <body>
      <ab xml:lang="la">
${sentences.join("\n")}
      </ab>
    </body>
  </text>
</TEI>
`;
}

document.querySelectorAll("[data-export]").forEach((link) => {
  link.addEventListener("click", (e) => {
    e.preventDefault();
    if (!result) return;
    const kind = link.dataset.export;
    if (kind === "csv") download("latin-reader.csv", toCsv(), "text/csv;charset=utf-8");
    if (kind === "conllu") download("latin-reader.conllu", toConllu(), "text/plain;charset=utf-8");
    if (kind === "tei") download("latin-reader.xml", toTei(), "application/xml;charset=utf-8");
  });
});

// ---------- shareable links ----------

function shareUrl() {
  if (!result || result.text.length > MAX_LINK_CHARS) return null;
  const params = new URLSearchParams({ text: result.text });
  if (result.era !== "classical") params.set("era", result.era);
  return `${location.origin}${location.pathname}?${params}`;
}

$("share-link").addEventListener("click", async (e) => {
  e.preventDefault();
  const note = $("share-status");
  const url = shareUrl();
  if (!url) {
    note.textContent = `Links work for passages up to ${MAX_LINK_CHARS.toLocaleString()} characters.`;
    return;
  }
  try {
    await navigator.clipboard.writeText(url);
    note.textContent = "Link copied.";
  } catch {
    window.prompt("Copy this link:", url);
  }
});

// ---------- start ----------

form.addEventListener("submit", (e) => {
  e.preventDefault();
  analyze();
});

const params = new URLSearchParams(location.search);
if (params.get("era") && [...eraSelect.options].some((o) => o.value === params.get("era"))) {
  eraSelect.value = params.get("era");
}
if (params.get("text")) {
  passage.value = params.get("text");
  analyze();
}
