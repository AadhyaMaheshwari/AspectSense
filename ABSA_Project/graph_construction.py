# Builds the aspect graph for one aspect.
# Nodes: the aspect, opinion words, negation cues and all other words.
# Edges: dependency links, aspect to opinion links and negation to opinion links.
# Improvement over the report: an opinion word is marked positive or negative AFTER negation
# is applied, so not good and not bad no longer give the same graph.

import networkx as nx
import config
from aspect_extraction import opinion_polarity, dependency_distance_graph
from negation_detection import analyse_negation


# Main graph builder (Algorithm 1 of the report).
def build_aspect_graph(doc, aspect_idx, negation_aware=True, polarity_labels=True,
                       radius=config.GRAPH_RADIUS, neg_v2=False):
    cues, scopes = analyse_negation(doc, neg_v2)
    cue_set = set(cues) if negation_aware else set()
    asp = set(aspect_idx)
    # All words of the aspect are merged into one node called ASP.
    A = "ASP"

    def node_of(i):
        return A if i in asp else i

    # Step 1: create a node for every word and give it a type.
    G = nx.Graph()
    G.add_node(A, ntype="ASPECT", label="ASPECT|" + "/".join(sorted({doc[i].pos_ for i in asp})[:1]),
               word=" ".join(doc[i].text for i in sorted(asp)))
    negated_by = {}
    for c in cue_set:
        for i in scopes[c]:
            negated_by.setdefault(i, []).append(c)
    opinion_nodes = []
    for t in doc:
        if t.i in asp:
            continue
        if t.i in cue_set:
            G.add_node(t.i, ntype="NEGATION", label=f"NEGATION|{t.pos_}", word=t.text)
        elif t.pos_ in config.OPINION_POS and opinion_polarity(t) != 0:
            pol = opinion_polarity(t)
            if negation_aware and t.i in negated_by:
                pol = -pol
            lab = f"OPINION|{t.pos_}"
            if polarity_labels:
                lab += "|+" if pol > 0 else "|-"
            G.add_node(t.i, ntype="OPINION", label=lab, word=t.text)
            opinion_nodes.append(t.i)
        else:
            G.add_node(t.i, ntype="OTHER", label=f"OTHER|{t.pos_}", word=t.text)
    # Step 2: connect each word to its head in the dependency tree.
    for t in doc:
        if t.head.i == t.i:
            continue
        u, v = node_of(t.i), node_of(t.head.i)
        if u != v:
            G.add_edge(u, v, rel=t.dep_)
    # Step 3: link the aspect to every opinion word within the radius.
    dg = dependency_distance_graph(doc)
    for o in opinion_nodes:
        d = min((nx.shortest_path_length(dg, a, o) for a in asp if nx.has_path(dg, a, o)),
                default=99)
        if d <= radius:
            G.add_edge(A, o, rel="ASP-OPN")
    # Step 4: link each negation cue to the opinion words inside its scope.
    for c in cue_set:
        for o in opinion_nodes:
            if o in scopes[c]:
                G.add_edge(c, o, rel="NEG-OPN")
    # Keep only the part of the graph around the aspect.
    return nx.ego_graph(G, A, radius=radius)
