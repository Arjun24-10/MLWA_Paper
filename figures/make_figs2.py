"""Figures for the scaled study: retrieval arms, degree effects, cross-graph census.

Same visual conventions as make_figs.py so the figure set stays coherent: DejaVu Sans,
9pt, 400dpi, ASCII only so nothing renders as a replacement box in Word.

Every number is read from the result JSON rather than typed in, so a figure cannot drift
away from the table it illustrates.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = r"C:\Users\Arjun\Desktop\paper"
OUT = os.path.join(PAPER, "figures")
os.makedirs(OUT, exist_ok=True)

NAVY = "#1f3864"
BLUE = "#2f6db5"
GREEN = "#1e7a51"
ORANGE = "#d9741a"
DARKRED = "#8d2f2f"
GREY = "#4a4a4a"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

ARM_STYLE = {
    "naive": ("naive (graph order)", DARKRED, "o", "-"),
    "kaping": ("embedding rerank", BLUE, "s", "-"),
    "classifier": ("relation filter, classifier", ORANGE, "^", "-"),
    "oracle": ("relation filter, oracle", GREEN, "D", "--"),
}


def load(rel):
    with open(os.path.join(PAPER, rel), encoding="utf-8") as fh:
        return json.load(fh)


def figure6():
    """precision@k and eviction@k for the four retrieval arms."""
    d = load("classifier_study/retrieval.json")
    ks = d["ks"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))

    for arm, (label, color, marker, ls) in ARM_STYLE.items():
        a = d["arms"][arm]
        axes[0].plot(ks, [a["k%d" % k]["precision"] for k in ks], marker=marker,
                     color=color, linestyle=ls, label=label, markersize=4.5, lw=1.6)
        axes[1].plot(ks, [a["k%d" % k]["eviction"] for k in ks], marker=marker,
                     color=color, linestyle=ls, label=label, markersize=4.5, lw=1.6)

    axes[0].set_ylabel("on-intent precision at k")
    axes[1].set_ylabel("answer eviction rate at k")
    for ax, title in zip(axes, ["(a) precision of the retrieved context",
                                "(b) queries with no on-intent fact retrieved"]):
        ax.set_xlabel("context size k (triples)")
        ax.set_xscale("log")
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.set_title(title, fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="center right")
    fig.savefig(os.path.join(OUT, "fig6_retrieval_arms.png"))
    plt.close(fig)


def figure7():
    """Everything degrades in delta, and everything is clean at delta = 1."""
    ret = load("classifier_study/retrieval.json")
    clf = load("classifier_study/classifier.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))

    ax = axes[0]
    for arm in ("naive", "kaping", "classifier"):
        label, color, marker, ls = ARM_STYLE[arm]
        by = ret["arms"][arm]["eviction_at_20_by_delta"]
        xs = sorted(int(k) for k in by)
        ax.plot(xs, [by[str(x)][0] for x in xs], marker=marker, color=color,
                linestyle=ls, label=label, markersize=4.5, lw=1.6)
    ax.set_xlabel("relation degree of the seed entity")
    ax.set_ylabel("answer eviction rate at k = 20")
    ax.set_title("(a) eviction rises with relation degree", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[1]
    by = clf["protocols"]["strict"]["constrained_accuracy_by_delta"]
    xs = sorted(int(k) for k in by)
    ax.plot(xs, [by[str(x)][0] for x in xs], marker="o", color=NAVY, lw=1.6,
            markersize=4.5)
    ax.axhline(1.0, color=GREY, lw=0.8, linestyle=":")
    ax.annotate("delta = 1: correct by construction\n(Proposition 4)",
                xy=(1, 1.0), xytext=(2.4, 0.93), fontsize=7.5, color=GREY,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8))
    ax.set_xlabel("relation degree of the seed entity")
    ax.set_ylabel("relation classification accuracy")
    ax.set_title("(b) the fix gets harder as degree rises", fontsize=9)
    ax.set_ylim(0.45, 1.06)

    for ax in axes:
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.set_xticks(xs)
    fig.savefig(os.path.join(OUT, "fig7_degree_effects.png"))
    plt.close(fig)


def figure8():
    """Cross-graph census, now with a general-domain graph and real questions."""
    het = load("hetionet_study/hetionet_census.json")
    pkg = load("primekg_study/census.json")
    wq = load("webqsp_study/webqsp_census.json")

    h = het["outgoing_definition"]
    p = pkg["outgoing_definition"]
    names = ["Hetionet", "PrimeKG", "WebQSP"]
    amb = [h["ambiguous_fraction"], p["ambiguous_fraction"], wq["ambiguous_fraction"]]
    prec = [h["precision_census"]["naive_precision_mean"],
            p["precision_census"]["naive_precision_mean"],
            wq["naive_precision_mean"]]
    delta = [h["delta_mean"], p["delta_mean"], wq["delta_mean"]]

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.4))
    colors = [BLUE, GREEN, DARKRED]

    for ax, vals, ylab, title, fmt in (
            (axes[0], amb, "fraction of entities with delta >= 2",
             "(a) how often conflation\nis possible", "%.1f%%"),
            (axes[1], delta, "mean relation degree",
             "(b) relation types\nper entity", "%.1f"),
            (axes[2], prec, "naive precision",
             "(c) share of context that\nanswers the query", "%.3f")):
        bars = ax.bar(range(3), vals, color=colors, width=0.6)
        for b, v in zip(bars, vals):
            txt = fmt % (100 * v) if fmt.endswith("%%") else fmt % v
            ax.text(b.get_x() + b.get_width() / 2, v, txt, ha="center",
                    va="bottom", fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.set_ylim(0, max(vals) * 1.22)

    for ax in axes:
        ax.set_xlabel("biomedical      biomedical      general", fontsize=7,
                      color=GREY)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT, "fig8_cross_graph.png"))
    plt.close(fig)


def figure9():
    """The split-protocol control: what a random split hides."""
    d = load("classifier_study/classifier.json")["protocols"]
    order = [("random", "random split"),
             ("entity", "unseen entities\nonly"),
             ("family", "unseen phrasings\nonly"),
             ("strict", "unseen phrasings\nAND entities")]
    vals = [d[k]["constrained"]["accuracy"] for k, _ in order]
    labels = [lab for _, lab in order]

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    colors = [GREY, GREY, BLUE, NAVY]
    bars = ax.bar(range(4), vals, color=colors, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, "%.3f" % v,
                ha="center", fontsize=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("relation classification accuracy")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_title("Evaluation protocol determines the headline number", fontsize=9)
    fig.savefig(os.path.join(OUT, "fig9_protocol_control.png"))
    plt.close(fig)


def figure10():
    """The context budget each graph forces, and the validation behind it."""
    d = load("primekg_study/budget.json")
    val = d["validation_hetionet"]["per_k"]
    graphs = ["Hetionet", "PrimeKG", "WebQSP"]
    colors = {"Hetionet": BLUE, "PrimeKG": GREEN, "WebQSP": DARKRED}

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # (a) predicted eviction against k, with the measured Hetionet points on top
    ax = axes[0]
    for g in graphs:
        pe = d["graphs"][g]["predicted_eviction"]
        ks = sorted(int(k) for k in pe)
        ax.plot(ks, [pe[str(k)] for k in ks], color=colors[g], lw=1.7, label=g)
    # The validation is paired on the strict test split, whose delta mix differs from the
    # whole-graph census, so its predicted curve is not the Hetionet line above.  Plot
    # both members of the pair or the reader compares the dots against the wrong curve.
    vk = [r["k"] for r in val]
    ax.plot(vk, [r["predicted_eviction"] for r in val], "o", mfc="none",
            mec=NAVY, markersize=7, mew=1.3, label="test split, predicted", zorder=5)
    ax.plot(vk, [r["measured_eviction"] for r in val], "o", color=NAVY,
            markersize=3.5, label="test split, measured", zorder=6)
    ax.axhline(0.05, color=GREY, lw=0.8, linestyle=":")
    ax.text(6, 0.065, "5% of queries lose the answer", fontsize=7, color=GREY)
    ax.set_xscale("log")
    ax.set_xlabel("context size k (triples)")
    ax.set_ylabel("answer eviction rate")
    ax.set_title("(a) predicted from structure, verified against measurement",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25, linewidth=0.6)

    # (b) the budget that follows, which is the practitioner-facing number
    ax = axes[1]
    targets = ["0.10", "0.05", "0.01"]
    width = 0.26
    for i, g in enumerate(graphs):
        vals = [d["graphs"][g]["required_k"][t]["triples"] for t in targets]
        xs = [j + (i - 1) * width for j in range(len(targets))]
        bars = ax.bar(xs, vals, width=width, color=colors[g], label=g)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.05, str(v), ha="center",
                    fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(["10%", "5%", "1%"])
    ax.set_xlabel("tolerated answer eviction rate")
    ax.set_ylabel("required context k (triples, log scale)")
    ax.set_title("(b) the budget each graph forces", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT, "fig10_context_budget.png"))
    plt.close(fig)


if __name__ == "__main__":
    figure6()
    figure7()
    figure8()
    figure9()
    figure10()
    print("wrote fig6_retrieval_arms, fig7_degree_effects, fig8_cross_graph, "
          "fig9_protocol_control, fig10_context_budget to %s" % OUT)
