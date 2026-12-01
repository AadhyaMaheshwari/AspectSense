# Turns every instance into three views: word features, character features and graph features.

import numpy as np
from collections import Counter
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
import config
from negation_detection import analyse_negation, negated_tokens
from aspect_extraction import dependency_distance_graph, opinion_polarity
from graph_construction import build_aspect_graph
import networkx as nx


# Counts positive and negative opinion words near the aspect and in the whole sentence, after negation is applied.
def _opinion_evidence(inst, neg_tag, radius, neg_v2):
    doc = inst.doc; asp = set(inst.aspect_idx)
    neg = negated_tokens(doc, neg_v2) if neg_tag else set()
    dg = doc.user_data.get("dg")
    if dg is None:
        dg = dependency_distance_graph(doc); doc.user_data["dg"] = dg
    near_p = near_n = all_p = all_n = flipped = 0
    for t in doc:
        if t.i in asp or t.pos_ not in config.OPINION_POS:
            continue
        pol = opinion_polarity(t)
        if pol == 0:
            continue
        was_neg = t.i in neg
        if was_neg:
            pol = -pol
        d = min((nx.shortest_path_length(dg, a, t.i) for a in asp if nx.has_path(dg, a, t.i)), default=99)
        if pol > 0:
            all_p += 1; near_p += d <= radius
        else:
            all_n += 1; near_n += d <= radius
        flipped += int(was_neg and d <= radius)
    return near_p, near_n, all_p, all_n, flipped


# A small summary of that evidence. It is switched off by default because it did not help.
def polarity_summary_vector(inst, neg_tag, radius, neg_v2):
    near_p, near_n, _, _, flipped = _opinion_evidence(inst, neg_tag, radius, neg_v2)
    net = near_p - near_n
    v = np.zeros(8)
    v[int(np.clip(net, -2, 2)) + 2] = 1.0
    cues, _ = analyse_negation(inst.doc, neg_v2)
    has_cue = len(cues) > 0
    v[5] = 1.0 if flipped > 0 else 0.0
    v[6] = 1.0 if (has_cue and flipped == 0) else 0.0
    v[7] = 1.0 if (near_p + near_n) == 0 else 0.0
    return v


# Turns the counts into extra words for the text view, for example nearpos_1.
def lexicon_evidence_tokens(inst, neg_tag, radius, neg_v2=False):
    near_p, near_n, all_p, all_n, _ = _opinion_evidence(inst, neg_tag, radius, neg_v2)
    return [f"nearpos_{min(near_p, 2)}", f"nearneg_{min(near_n, 2)}",
            f"sentpos_{min(all_p, 3)}", f"sentneg_{min(all_n, 3)}",
            "nearnet_" + ("pos" if near_p > near_n else "neg" if near_n > near_p else "zero"),
            "sentnet_" + ("pos" if all_p > all_n else "neg" if all_n > all_p else "zero")]


# Builds the text used by the word and character views.
# Words inside a negation scope get a not_ prefix and words near the aspect get a loc_ prefix.
def build_text_view(inst, neg_tag=False, local_ctx=False, radius=config.GRAPH_RADIUS, lex_tokens=False,
                    neg_v2=False, drop_cues=False):
    doc = inst.doc
    asp = set(inst.aspect_idx)
    neg = negated_tokens(doc, neg_v2) if neg_tag else set()
    cue_set = set(analyse_negation(doc, neg_v2)[0]) if (neg_tag and drop_cues) else set()
    toks = []
    for t in doc:
        if t.is_punct or t.is_space:
            continue
        w = t.lower_
        if t.i in asp:
            continue
        # Drop the cue word itself, so the model does not simply learn that not means negative.
        if t.i in cue_set:
            continue
        toks.append(("not_" + w) if t.i in neg else w)
        if t.i in neg and w in ("not", "n't"):
            toks[-1] = w
    view = " ".join(toks) + " " + inst.term.lower()
    # Add the words close to the aspect.
    if local_ctx:
        dg = doc.user_data.get("dg")
        if dg is None:
            dg = dependency_distance_graph(doc); doc.user_data["dg"] = dg
        loc = []
        for t in doc:
            if t.i in asp or t.is_punct:
                continue
            d = min((nx.shortest_path_length(dg, a, t.i) for a in asp if nx.has_path(dg, a, t.i)), default=99)
            if d <= radius:
                w = t.lower_
                if t.i in cue_set:
                    continue
                loc.append("loc_" + (("not_" + w) if (neg_tag and t.i in neg) else w))
        view += " " + " ".join(loc)
    # Add the opinion evidence words.
    if lex_tokens:
        view += " " + " ".join(lexicon_evidence_tokens(inst, neg_tag, radius, neg_v2))
    # Add a marker: negflip if negation flipped an opinion word, negempty if it had nothing to flip.
    if drop_cues and neg_tag:
        pv = polarity_summary_vector(inst, neg_tag, radius, neg_v2)
        view += " negflip" * int(pv[5]) + " negempty" * int(pv[6])
    return view


# Weisfeiler Lehman graph features: every node label is updated using the labels of its neighbours,
# and then we count the labels we see. This gives a numeric vector for a graph.
class WLFeaturizer:
    def __init__(self, T=config.WL_ITERATIONS):
        self.T = T
        self.table = {}

    # Gives every new label a number.
    def _id(self, key):
        return self.table.setdefault(key, len(self.table))

    # Counts the labels at round 0 and after each Weisfeiler Lehman round.
    def graph_features(self, G):
        lab = {v: d["label"] for v, d in G.nodes(data=True)}
        feats = Counter()
        cur = {v: self._id(("L0", lab[v])) for v in G}
        feats.update((0, c) for c in cur.values())
        for t in range(1, self.T + 1):
            nxt = {}
            for v in G:
                nb = sorted((G.edges[v, u].get("rel", ""), cur[u]) for u in G[v])
                nxt[v] = self._id((cur[v], tuple(nb)))
            cur = nxt
            feats.update((t, c) for c in cur.values())
        return feats

    # Packs the counts into a sparse matrix.
    def transform(self, graphs, ncols=2 ** 20):
        rows, cols, vals = [], [], []
        for r, G in enumerate(graphs):
            for (t, c), n in self.graph_features(G).items():
                rows.append(r); cols.append(c * (self.T + 1) + t); vals.append(n)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(graphs), ncols), dtype=np.float64)


# Builds all three views. The options let us switch each improvement on or off,
# which we need for the ablation study.
class FeatureExtractor:
    def __init__(self, negation_aware=True, polarity_labels=True, neg_tag=True, local_ctx=True, lex_tokens=True,
                 use_char=True, use_graph=True, radius=config.GRAPH_RADIUS, T=config.WL_ITERATIONS,
                 neg_v2=False, drop_cues=False, pol_weight=0.0):
        self.opt = dict(negation_aware=negation_aware, polarity_labels=polarity_labels,
                        neg_tag=neg_tag, local_ctx=local_ctx, lex_tokens=lex_tokens, radius=radius,
                        neg_v2=neg_v2 and negation_aware, drop_cues=drop_cues and negation_aware,
                        pol_weight=pol_weight)
        self.word = TfidfVectorizer(ngram_range=config.WORD_NGRAM, sublinear_tf=True, lowercase=False,
                                    token_pattern=r"[^\s]+")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=config.CHAR_NGRAM,
                                    sublinear_tf=True, min_df=config.CHAR_MIN_DF, lowercase=False)
        self.wl = WLFeaturizer(T)

    # One aspect graph per instance.
    def graphs(self, insts):
        o = self.opt
        return [build_aspect_graph(i.doc, i.aspect_idx, o["negation_aware"], o["polarity_labels"], o["radius"], o["neg_v2"])
                for i in insts]

    # One text view per instance.
    def views(self, insts):
        o = self.opt
        return [build_text_view(i, o["neg_tag"], o["local_ctx"], o["radius"], o["lex_tokens"],
                                o["neg_v2"], o["drop_cues"]) for i in insts]

    # Learns the vocabularies on the training data only.
    def fit(self, insts):
        txt = self.views(insts)
        self.word.fit(txt); self.char.fit(txt)
        self.wl.transform(self.graphs(insts))
        return self

    # Builds the feature matrices. We also store how many words are known (coverage) and
    # whether the graph has an aspect to opinion link. The gates use both.
    def transform(self, insts, graphs=None):
        txt = self.views(insts)
        graphs = graphs if graphs is not None else self.graphs(insts)
        vocab = self.word.vocabulary_
        cov = np.array([np.mean([w in vocab for w in v.split()]) if v.split() else 0.0 for v in txt])
        has_opn = np.array([any(d.get("rel") == "ASP-OPN" for _, _, d in g.edges(data=True)) for g in graphs])
        gview = self.wl.transform(graphs)
        if self.opt["pol_weight"] > 0:
            o = self.opt
            pv = np.stack([polarity_summary_vector(i, o["neg_tag"], o["radius"], o["neg_v2"]) for i in insts])
            gview = sparse.hstack([gview, sparse.csr_matrix(o["pol_weight"] * pv)]).tocsr()
        return {"word": self.word.transform(txt), "char": self.char.transform(txt),
                "graph": gview, "graphs": graphs,
                "has_neg": np.array([any(d["ntype"] == "NEGATION" for _, d in g.nodes(data=True)) for g in graphs]),
                "has_opn": has_opn, "coverage": cov}


# Gives each sample a small weight for each view. A sample with many unknown words trusts the
# word view less, and a graph with no opinion link trusts the graph view less. Never below the floor.
def make_gates(feats, floor=0.4):
    cov = feats["coverage"]
    s_word = floor + (1 - floor) * cov
    s_char = floor + (1 - floor) * (1.0 - 0.5 * cov)
    s_graph = np.where(feats["has_opn"], 1.0, floor)
    return np.stack([s_word, s_char, s_graph], 1)
