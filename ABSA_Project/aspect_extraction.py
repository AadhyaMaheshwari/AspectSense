# Finds aspect words and opinion words.
# Gold aspects are used when we have them. For raw text we use simple rules.
# Opinion words come from the Hu and Liu lexicon.

import networkx as nx
import config

_LEX = None


# Reads the positive and negative word lists once.
def load_opinion_lexicon():
    global _LEX
    if _LEX is None:
        import nltk
        try:
            from nltk.corpus import opinion_lexicon as ol
            ol.positive()
        except LookupError:
            nltk.download("opinion_lexicon", quiet=True)
            from nltk.corpus import opinion_lexicon as ol
        _LEX = {w: 1 for w in ol.positive()}
        _LEX.update({w: -1 for w in ol.negative()})
        # A few common review words that the lexicon misses.
        _LEX.update({"works": 1, "fast": 1, "slow": -1, "overpriced": -1, "unhelpful": -1,
                     "rude": -1, "delicious": 1, "tasty": 1, "friendly": 1})
        # These words are too neutral to count as opinions.
        for w in ("okay", "average", "moderate", "decent", "fine", "nothing", "special"):
            _LEX.pop(w, None)
    return _LEX


# Returns positive, negative or zero for a word. If the word is missing we try its base form.
def opinion_polarity(tok):
    lex = load_opinion_lexicon()
    return lex.get(tok.lower_, lex.get(tok.lemma_.lower(), 0))


# Lists the opinion words of a sentence.
def find_opinion_tokens(doc, exclude=()):
    out = []
    for t in doc:
        if t.i in exclude or t.pos_ not in config.OPINION_POS:
            continue
        p = opinion_polarity(t)
        if p != 0:
            out.append(t.i)
    return out


# The dependency tree as a graph, so we can count the steps between two words.
def dependency_distance_graph(doc):
    g = nx.Graph()
    g.add_nodes_from(t.i for t in doc)
    for t in doc:
        if t.head.i != t.i:
            g.add_edge(t.i, t.head.i)
    return g

# Words that should never be treated as aspects.
_STOP_ASPECTS = {"i", "it", "this", "that", "thing", "things", "one", "lot", "bit", "way", "time",
                 "everything", "something", "anything", "nothing", "someone", "which", "what",
                 "you", "we", "they", "he", "she", "me", "us", "them", "other", "day", "year",
                 "month", "week", "people", "guy", "guys", "reviewer", "review", "customers", "customer"}


# Rule based aspect finder: a noun that has an opinion word within 3 steps in the tree.
def extract_aspects(doc, max_hops=3):
    g = dependency_distance_graph(doc)
    ops = find_opinion_tokens(doc)
    out, used = [], set()
    for t in doc:
        if t.pos_ not in ("NOUN", "PROPN") or t.lower_ in _STOP_ASPECTS or t.is_stop:
            continue
        # Skip a noun that is only part of a longer aspect, like battery in battery life.
        if t.dep_ == "compound" and t.head.pos_ in ("NOUN", "PROPN"):
            continue
        # Nouns like problem or love are opinions, not aspects.
        if opinion_polarity(t) != 0:
            continue
        near = any(nx.has_path(g, t.i, o) and nx.shortest_path_length(g, t.i, o) <= max_hops
                   for o in ops if o != t.i)
        if not near:
            continue
        left = t.i
        while left - 1 >= 0 and doc[left - 1].dep_ == "compound" and doc[left - 1].head.i == left:
            left -= 1
        if (left, t.i) in used:
            continue
        used.add((left, t.i))
        s, e = doc[left].idx, doc[t.i].idx + len(doc[t.i].text)
        out.append((s, e, doc.text[s:e]))
    return out


# Used when no aspect is found. We take the first noun, or the main verb.
def fallback_aspect(doc):
    for t in doc:
        if t.pos_ in ("NOUN", "PROPN") and t.lower_ not in _STOP_ASPECTS:
            return (t.idx, t.idx + len(t.text), t.text)
    r = [t for t in doc if t.dep_ == "ROOT"][0]
    return (r.idx, r.idx + len(r.text), r.text)


# Checks how many gold aspects our rules find. An overlap counts as a match.
def evaluate_extraction(instances, gold_by_sentence):
    tp = fp = fn = 0
    for sent, doc in gold_by_sentence["docs"].items():
        gold = {(s, e) for (s, e) in gold_by_sentence["spans"][sent]}
        pred = {(s, e) for (s, e, _) in extract_aspects(doc)}
        matched = {g for g in gold if any(p[0] < g[1] and g[0] < p[1] for p in pred)}
        tp += len(matched); fn += len(gold) - len(matched)
        fp += len([p for p in pred if not any(p[0] < g[1] and g[0] < p[1] for g in gold)])
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}
