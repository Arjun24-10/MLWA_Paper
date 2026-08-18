"""Turn the Hetionet census into the numbers and figures the manuscript needs."""
import json
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CENSUS = os.path.join(HERE, "census")
FIGS = r"C:\Users\Arjun\Desktop\paper\figures"
os.makedirs(FIGS, exist_ok=True)

NAVY, BLUE, GREEN, ORANGE, DARKRED, GREY = (
    "#1f3864", "#2f6db5", "#1e7a51", "#d9741a", "#8d2f2f", "#4a4a4a")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "savefig.dpi": 400, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.12})

report = json.load(open(os.path.join(CENSUS, "hetionet_census.json")))
pairs_out = json.load(open(os.path.join(CENSUS, "pairs_outgoing.json")))
pairs_inc = json.load(open(os.path.join(CENSUS, "pairs_incident.json")))

# Entity types a user actually poses questions about. The remaining Hetionet
# metanodes (Side Effect, Biological Process, Cellular Component, Molecular
# Function, Pathway, Symptom) are ontology leaves that only ever appear as edge
# targets, so they cannot be seed entities in an entity-linked pipeline.
QUERYABLE = {"Compound", "Disease", "Gene", "Anatomy", "Pharmacologic Class"}

out = {}
for tag, key, pairs in (("outgoing", "outgoing_definition", pairs_out),
                        ("incident", "incident_definition", pairs_inc)):
    d = report[key]
    bt = d["by_entity_type"]
    q_ent = sum(v["entities"] for k, v in bt.items() if k in QUERYABLE)
    q_amb = sum(v["ambiguous"] for k, v in bt.items() if k in QUERYABLE)
    precs = [p["precision"] for p in pairs]
    n = len(precs)
    out[tag] = {
        "entities_with_edges": d["entities_with_at_least_one_edge"],
        "ambiguous_fraction_all": d["ambiguous_fraction"],
        "queryable_entities": q_ent,
        "queryable_ambiguous": q_amb,
        "queryable_ambiguous_fraction": round(q_amb / q_ent, 4),
        "delta_mean": d["delta_mean"],
        "delta_max": d["delta_max"],
        "query_slots": n,
        "naive_precision_mean": round(statistics.mean(precs), 4),
        "naive_precision_median": round(statistics.median(precs), 4),
        "filtered_precision": 1.0,
        "naive_leakage": 1.0,
        "filtered_leakage": 0.0,
        "confluent_fraction": d["precision_census"]["confluent_fraction"],
        "frac_slots_below_0_5": round(sum(1 for p in precs if p < 0.5) / n, 4),
        "frac_slots_below_0_1": round(sum(1 for p in precs if p < 0.1) / n, 4),
        "by_entity_type": {
            k: {
                "entities": bt[k]["entities"],
                "ambiguous_fraction": bt[k]["ambiguous_fraction"],
                "delta_mean": bt[k]["delta_mean"],
                "naive_precision_mean":
                    d["precision_census"]["by_entity_type"].get(k, {}).get(
                        "naive_precision_mean"),
                "naive_precision_median":
                    d["precision_census"]["by_entity_type"].get(k, {}).get(
                        "naive_precision_median"),
            }
            for k in sorted(bt) if k in QUERYABLE
        },
    }

with open(os.path.join(CENSUS, "manuscript_numbers.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))


# ------------------------------------------------------- Figure 3
def figure3():
    d = report["outgoing_definition"]["by_entity_type"]
    kinds = [k for k in ("Compound", "Disease", "Gene", "Anatomy",
                         "Pharmacologic Class") if k in d]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    fracs = [d[k]["ambiguous_fraction"] * 100 for k in kinds]
    counts = [d[k]["entities"] for k in kinds]
    bars = ax.barh(range(len(kinds)), fracs, color=NAVY, height=0.6)
    bars[0].set_color(DARKRED)
    ax.set_yticks(range(len(kinds)))
    ax.set_yticklabels(["%s\n(n=%s)" % (k, format(c, ",")) for k, c in zip(kinds, counts)],
                       fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Entities with two or more outgoing relation types (%)")
    for i, f in enumerate(fracs):
        ax.text(f + 1.5, i, "%.1f%%" % f, va="center", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("(a) Conflation risk by entity type", fontsize=10,
                 fontweight="bold", loc="left")

    ax = axes[1]
    hist = report["outgoing_definition"]["delta_histogram"]
    xs = sorted(int(k) for k in hist)
    ys = [hist[str(x)] for x in xs]
    cols = [GREEN if x == 1 else NAVY for x in xs]
    ax.bar(xs, ys, color=cols, width=0.7)
    ax.set_xlabel("Relation degree  $\\delta(e)$")
    ax.set_ylabel("Entities")
    ax.set_xticks(xs)
    ax.spines[["top", "right"]].set_visible(False)
    ax.annotate("conflation\nimpossible", xy=(1, ys[0]), xytext=(1.45, max(ys) * 0.82),
                fontsize=8, color=GREEN, ha="left",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax.set_title("(b) Distribution of relation degree", fontsize=10,
                 fontweight="bold", loc="left")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig3_hetionet_census.png"))
    plt.close(fig)


# ------------------------------------------------------- Figure 4
def figure4():
    precs = [p["precision"] for p in pairs_out]
    mean = statistics.mean(precs)
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.hist(precs, bins=50, range=(0, 1), color=NAVY, edgecolor="white", linewidth=0.4)
    ax.axvline(mean, color=ORANGE, lw=1.8,
               label="Hetionet mean = %.3f  (n = %s)" % (mean, format(len(precs), ",")))
    ax.axvline(0.350, color=DARKRED, lw=1.8, ls="--",
               label="11-edge study (Table 1) = 0.350")
    ax.axvline(1.0, color=GREEN, lw=2.2,
               label="relation-filtered = 1.000")
    ax.set_xlabel("Fact precision of relation-agnostic one-hop traversal")
    ax.set_ylabel("Query slots (entity, relation)")
    ax.set_xlim(0, 1.03)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Naive traversal precision across 17,561 ambiguous Hetionet entities",
                 fontsize=10, fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig4_precision_distribution.png"))
    plt.close(fig)


figure3()
figure4()
print("\nfigures written to", FIGS)
