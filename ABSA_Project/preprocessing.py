# Cleans the text and parses each sentence with spaCy (words, parts of speech, dependency tree).
# One instance means one sentence together with one of its aspects.

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional
import spacy
import config

_NLP = None
_PARSE_CACHE = {}


# Loads the spaCy English model once and reuses it.
def get_nlp():
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm", disable=["ner"])
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            _NLP = spacy.load("en_core_web_sm", disable=["ner"])
    return _NLP


# Very light cleaning, so the character positions of the aspects stay correct.
def clean_text(text: str) -> str:
    text = str(text).replace(" ", " ").replace("\t", " ")
    return text


# Parses sentences and remembers the result, because one sentence is used many times.
def parse_sentences(sentences: List[str], batch_size=256):
    nlp = get_nlp()
    todo = [s for s in dict.fromkeys(sentences) if s not in _PARSE_CACHE]
    for s, d in zip(todo, nlp.pipe(todo, batch_size=batch_size)):
        _PARSE_CACHE[s] = d
    return [_PARSE_CACHE[s] for s in sentences]


# One sentence and aspect pair, together with everything we need to know about it.
@dataclass


class Instance:
    sent_id: Any
    sentence: str
    term: str
    start: int
    end: int
    label: Optional[str]
    domain: str = ""
    doc: Any = None
    aspect_idx: List[int] = field(default_factory=list)


# Turns the character positions of an aspect into word positions.
def char_span_to_tokens(doc, start, end):
    idx = [t.i for t in doc if t.idx < end and (t.idx + len(t.text)) > start]
    return idx


# Turns the data table into a list of instances. Aspects that match no word are skipped.
def build_instances(df, label_col="label"):
    sents = [clean_text(s) for s in df["sentence"]]
    docs = parse_sentences(sents)
    out = []
    for (row, s, d) in zip(df.itertuples(index=False), sents, docs):
        idx = char_span_to_tokens(d, int(row.start), int(row.end))
        if not idx:
            continue
        out.append(Instance(row.sent_id, s, row.term, int(row.start), int(row.end),
                            getattr(row, label_col), getattr(row, "domain", ""), d, idx))
    return out
