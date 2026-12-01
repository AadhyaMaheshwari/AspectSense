# Finds negation cues such as not, never and no, and the words they affect (the scope).

import config


# Filters out phrases that look negative but are not, like not only or couldn't be happier.
def _is_idiom(doc, i):
    nxt = doc[i + 1].lower_ if i + 1 < len(doc) else ""
    if nxt in config.NEG_IDIOM_NEXT:
        return True
    prev = doc[i - 1].lower_ if i > 0 else ""
    if prev in ("can", "ca", "could") or doc[i].lower_ == "cannot":
        window = {t.lower_ for t in doc[i + 1:i + 9]}
        if window & config.NEG_INTENSIFIERS:
            return True
    return False


# A word is a cue if it is in our list or if the parser marks it as a negation.
def detect_negation_cues(doc, v2=False):
    cues = []
    for t in doc:
        low = t.lower_
        is_cue = low in config.NEGATION_LEXICON or t.dep_ == "neg" or t.norm_ == "not"
        if v2 and low in config.NEG_EXTENDED_CUES:
            is_cue = True
        if is_cue and not (v2 and _is_idiom(doc, t.i)):
            cues.append(t.i)
    return cues


# Punctuation and words like but end a negation scope.
def _is_clause_boundary(t):
    if t.text in config.CLAUSE_BREAK_PUNCT or t.is_punct:
        return True
    if t.lower_ in config.CLAUSE_BREAK_WORDS:
        return True
    if t.lower_ == "and" and t.pos_ == "CCONJ":
        for c in t.head.children:
            if c.dep_ == "conj" and c.i > t.i and any(
                    g.dep_ in ("nsubj", "nsubjpass") for g in c.children):
                return True
    return False


# Original scope: the head word of the cue with its subtree, cut at clause boundaries.
def negation_scope(doc, cue_i):
    cue = doc[cue_i]
    head = cue.head
    subtree = {t.i for t in head.subtree}
    left = cue_i
    while left - 1 >= 0 and not _is_clause_boundary(doc[left - 1]):
        left -= 1
    right = cue_i
    while right + 1 < len(doc) and not _is_clause_boundary(doc[right + 1]):
        right += 1
    scope = {i for i in subtree if left <= i <= right}
    # Make sure the head word is included, for cases like no problems.
    scope.add(head.i)
    scope.discard(cue_i)
    return scope


# Improved scope: only the next few words to the right of the cue, never past a clause boundary.
def negation_scope_v2(doc, cue_i):
    scope, j = set(), cue_i + 1
    while j < len(doc) and not _is_clause_boundary(doc[j]) and len(scope) < config.NEG_WINDOW:
        scope.add(j); j += 1
    return scope


# Gives the cues and their scopes for a sentence. The result is saved so we do not repeat the work.
def analyse_negation(doc, v2=False):
    key = "neg_cache_v2" if v2 else "neg_cache"
    if doc.user_data.get(key) is None:
        cues = detect_negation_cues(doc, v2)
        scope_fn = negation_scope_v2 if v2 else negation_scope
        doc.user_data[key] = (cues, {c: scope_fn(doc, c) for c in cues})
    return doc.user_data[key]


# All the words that sit inside some negation scope.
def negated_tokens(doc, v2=False):
    cues, scopes = analyse_negation(doc, v2)
    out = set()
    for c in cues:
        out |= scopes[c]
    return out
