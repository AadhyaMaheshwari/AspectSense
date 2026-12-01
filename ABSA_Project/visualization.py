# All the plots. Each figure is shown in the notebook and saved in the results folder.

import os
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import config

# Colours used in the plots.
PALETTE = {"ASPECT": "#F28E2B", "OPINION": "#59A14F", "NEGATION": "#E15759", "OTHER": "#BAB0AC"}
PROPOSED_COLOR, OTHER_COLOR = "#D62728", "#4C78A8"


# Saves a figure and shows it.
def _save(fig, name, show=True):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


# How many positive, neutral and negative aspects each dataset has.
def plot_label_distribution(dfs, name="fig_label_distribution.png", show=True):
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.25; x = np.arange(len(dfs))
    for k, l in enumerate(config.LABELS):
        ax.bar(x + (k - 1) * w, [(d["label"] == l).sum() for d in dfs.values()], w, label=l)
    ax.set_xticks(x); ax.set_xticklabels(list(dfs), rotation=15); ax.set_yscale("log")
    ax.set_ylabel("aspect instances (log)"); ax.set_title("Polarity distribution per dataset"); ax.legend()
    return _save(fig, name, show)


# Bar chart of one metric for all models. Our model is highlighted.
def plot_model_comparison(df, metric, title, name, show=True, highlight="SAMKL+ (proposed)"):
    df = df.sort_values(metric)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 1.2))
    cols = [PROPOSED_COLOR if m == highlight else OTHER_COLOR for m in df["model"]]
    ax.barh(df["model"], df[metric], xerr=df.get(metric + "_std", None), color=cols, capsize=3)
    sd = df[metric + "_std"].values if (metric + "_std") in df else np.zeros(len(df))
    for y, (v, e) in enumerate(zip(df[metric], sd)):
        ax.text(v + e + 0.008, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel(metric.replace("_", " ")); ax.set_title(title); ax.set_xlim(0, min(1.0, (df[metric] + sd).max() + 0.12))
    return _save(fig, name, show)


# Confusion matrix with counts and percentages.
def plot_confusion(cm, title, name, show=True):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.0%})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(config.LABELS, rotation=20); ax.set_yticks(range(3)); ax.set_yticklabels(config.LABELS)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    return _save(fig, name, show)


# Bar chart for the ablation study.
def plot_ablation(df, metric, title, name, show=True):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cols = [PROPOSED_COLOR if m.startswith("Complete") else OTHER_COLOR for m in df["model"]]
    ax.bar(range(len(df)), df[metric], yerr=df.get(metric + "_std", None), color=cols, capsize=3)
    ax.set_xticks(range(len(df))); ax.set_xticklabels(df["model"], rotation=20, ha="right")
    sd = df[metric + "_std"].values if (metric + "_std") in df else np.zeros(len(df))
    for i, (v, e) in enumerate(zip(df[metric], sd)):
        ax.text(i + 0.06, v + e + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    lo = max(0, df[metric].min() - 0.08); ax.set_ylim(lo, (df[metric] + sd).max() + 0.05)
    ax.set_ylabel(metric.replace("_", " ")); ax.set_title(title)
    return _save(fig, name, show)


# Validation accuracy and macro F1 after each SAMKL round.
def plot_training_curves(trace_df, title, name, show=True):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for C, g in trace_df.groupby("C"):
        axs[0].plot(g["iteration"], g["val_accuracy"], marker="o", label=f"C={C}")
        axs[1].plot(g["iteration"], g["val_macro_f1"], marker="o", label=f"C={C}")
    axs[0].set_title("validation accuracy"); axs[1].set_title("validation macro-F1")
    for a in axs:
        a.set_xlabel("SAMKL outer iteration"); a.grid(alpha=.3)
    axs[0].legend(); fig.suptitle(title)
    return _save(fig, name, show)


# The learned weights of the word, character and graph kernels.
def plot_kernel_weights(gamma_by_model, name="fig_kernel_weights.png", show=True):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(3); w = 0.8 / max(len(gamma_by_model), 1)
    for k, (m, g) in enumerate(gamma_by_model.items()):
        ax.bar(x + k * w, g, w, label=m)
    ax.set_xticks(x + w * (len(gamma_by_model) - 1) / 2); ax.set_xticklabels(["word K1", "char K2", "graph K3"])
    ax.set_ylabel("global weight $\\gamma_p$"); ax.set_title("Learned kernel weights"); ax.legend(fontsize=8)
    return _save(fig, name, show)


# Accuracy on all sentences compared with accuracy on negated sentences.
def plot_negation_effect(df, name="fig_negated_subset.png", show=True):
    fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(len(df)); w = 0.38
    ax.bar(x - w / 2, df["accuracy"], w, label="all test instances", color=OTHER_COLOR)
    ax.bar(x + w / 2, df["neg_accuracy"], w, label="negated instances only", color=PROPOSED_COLOR)
    ax.set_xticks(x); ax.set_xticklabels(df["model"], rotation=20, ha="right"); ax.legend(); ax.set_ylabel("accuracy")
    ax.set_title("Effect of negation: accuracy on negated vs all instances")
    return _save(fig, name, show)


# Draws one aspect graph, coloured by node type.
def draw_aspect_graph(G, title="", name=None, show=True):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    pos = nx.spring_layout(G, seed=7, k=1.2)
    types = nx.get_node_attributes(G, "ntype")
    for t, c in PALETTE.items():
        nodes = [n for n in G if types[n] == t]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=c, node_size=900, ax=ax, label=t)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#888", width=1.5)
    lab = {n: (G.nodes[n].get("word", str(n))) for n in G}
    nx.draw_networkx_labels(G, pos, labels=lab, font_size=8, ax=ax)
    nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "rel"), font_size=7, ax=ax)
    ax.set_title(title); ax.legend(scatterpoints=1, fontsize=8); ax.axis("off")
    return _save(fig, name or "fig_aspect_graph.png", show)


# Block diagram of the whole framework.
def plot_block_diagram(name="fig_block_diagram.png", show=True):
    stages = ["Input\nreview", "Pre-\nprocessing\n(spaCy)", "Aspect &\nopinion\nidentification", "Negation cue\n& scope",
              "Heterogeneous\naspect graph", "3 kernels\nword / char /\ngraph", "Adaptive\nkernel\nweights", "SVM\n(one-vs-rest)",
              "Aspect\nsentiment"]
    fig, ax = plt.subplots(figsize=(14, 2.8)); ax.axis("off")
    for k, s in enumerate(stages):
        c = {4: "#FBE5D6", 5: "#DDEBF7", 6: "#E2F0D9", 7: "#E2F0D9", 3: "#FADBD8"}.get(k, "#F2F2F2")
        ax.text(k * 1.6, 0.5, s, ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.5", fc=c, ec="#555"))
        if k < len(stages) - 1:
            ax.annotate("", xy=((k + 1) * 1.6 - 0.62, 0.5), xytext=(k * 1.6 + 0.62, 0.5),
                        arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.set_xlim(-0.8, (len(stages) - 1) * 1.6 + 0.8); ax.set_ylim(0, 1)
    ax.set_title("Block diagram of the negation-aware SAMKL framework", fontsize=11)
    return _save(fig, name, show)
