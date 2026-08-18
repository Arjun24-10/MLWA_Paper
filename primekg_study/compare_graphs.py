"""Combine the Hetionet and PrimeKG censuses into the numbers the manuscript reports.

Produces one JSON holding every figure quoted in the text, plus the cross-graph
comparison table and Figure 5.  Restricting to queryable entity types is done here
rather than in the census so that the raw all-type numbers stay auditable.
"""
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
HET = os.path.join(HERE, "census")
PKG = os.path.join(HERE, "census_primekg")
FIGS = r"C:\Users\Arjun\Desktop\paper\figures"
OUT = os.path.join(HERE, "census")

NAVY, BLUE, GREEN, ORANGE, DARKRED, GREY = (
    "#1f3864", "#2f6db5", "#1e7a51", "#d9741a", "#8d2f2f", "#4a4a4a")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "savefig.dpi": 400, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.12})

# Entity types that can plausibly be the seed of an entity-linked question.  The
# excluded types are ontology annotation terms that occur as edge targets.
QUERYABLE = {
    "Hetionet v1.0": {"Compound", "Disease", "Gene", "Anatomy", "Pharmacologic Class"},
    "PrimeKG": {"drug", "disease", "gene/protein", "anatomy", "exposure"},
}

# Types paired across the two graphs, for the like-for-like comparison.
ALIGNED = [("drugs", "Compound", "drug"),
           ("diseases", "Disease", "disease"),
           ("genes / proteins", "Gene", "gene/protein"),
           ("anatomy", "Anatomy", "anatomy")]


def load(path, name):
    return json.load(open(os.path.join(path, name)))


def block(report, key, pairs, queryable):
    """Summarise one (graph, degree-model) pair, all types and queryable-only."""
    d = report[key]
    if d.get("degenerate"):
        return {"degenerate": True, "reason": d["reason"]}
    bt = d["by_entity_type"]
    q_ent = sum(v["entities"] for k, v in bt.items() if k in queryable)
    q_amb = sum(v["ambiguous"] for k, v in bt.items() if k in queryable)
    q_precs = [p["precision"] for p in pairs if p["kind"] in queryable]
    all_precs = [p["precision"] for p in pairs]

    def stats(v):
        n = len(v)
        if not n:
            return None
        mean = statistics.mean(v)
        ci = 1.96 * statistics.pstdev(v) / (n ** 0.5)
        return {
            "query_slots": n,
            "mean": round(mean, 4),
            "ci95": [round(mean - ci, 4), round(mean + ci, 4)],
            "median": round(statistics.median(v), 4),
            "frac_below_0_5": round(sum(1 for p in v if p < 0.5) / n, 4),
            "frac_below_0_1": round(sum(1 for p in v if p < 0.1) / n, 4),
        }

    return {
        "all_types": {
            "entities": d["entities_with_at_least_one_edge"],
            "ambiguous": d["ambiguous_entities"],
            "ambiguous_fraction": d["ambiguous_fraction"],
            "delta_mean": d["delta_mean"],
            "delta_max": d["delta_max"],
            "naive_precision": stats(all_precs),
        },
        "queryable_only": {
            "entities": q_ent,
            "ambiguous": q_amb,
            "ambiguous_fraction": round(q_amb / q_ent, 4) if q_ent else None,
            "naive_precision": stats(q_precs),
        },
        "confluent_fraction": d["precision_census"]["confluent_fraction"],
        "confluent_entities": d["precision_census"]["confluent_entities"],
        "by_entity_type": {
            k: {
                "entities": bt[k]["entities"],
                "ambiguous_fraction": bt[k]["ambiguous_fraction"],
                "delta_mean": bt[k]["delta_mean"],
                "delta_max": bt[k]["delta_max"],
                "naive_precision_mean":
                    d["precision_census"]["by_entity_type"].get(k, {}).get("naive_precision_mean"),
                "naive_precision_median":
                    d["precision_census"]["by_entity_type"].get(k, {}).get("naive_precision_median"),
            }
            for k in sorted(bt) if k in queryable
        },
    }


def main():
    het = load(HET, "hetionet_census.json")
    pkg = load(PKG, "census.json")
    het_out = load(HET, "pairs_outgoing.json")
    het_inc = load(HET, "pairs_incident.json")
    pkg_out = load(PKG, "pairs_outgoing.json")

    combined = {
        "hetionet": {
            "graph": het["graph"],
            "nodes": het["nodes_total"],
            "edges": het["edges_total"],
            "relation_types": het["relation_types"],
            "stores_both_directions": False,
            "outgoing": block(het, "outgoing_definition", het_out,
                              QUERYABLE["Hetionet v1.0"]),
            "incident": block(het, "incident_definition", het_inc,
                              QUERYABLE["Hetionet v1.0"]),
        },
        "primekg": {
            "graph": pkg["graph"],
            "nodes": pkg["nodes_total"],
            "edge_rows": pkg["edge_rows_read"],
            "edges_undirected": pkg["edges_distinct"] // 2,
            "relation_types": pkg["relation_types"],
            "stores_both_directions": pkg["stores_both_directions"],
            "reciprocation_rate": round(pkg["edges_reciprocated"] / pkg["edges_distinct"], 4),
            "outgoing": block(pkg, "outgoing_definition", pkg_out, QUERYABLE["PrimeKG"]),
            "incident": {"degenerate": True,
                         "reason": pkg["incident_definition"]["reason"]},
        },
        "toy_graph_reference": {"naive_precision": 0.35, "edges": 11, "queries": 16},
    }
    with open(os.path.join(OUT, "combined_numbers.json"), "w") as fh:
        json.dump(combined, fh, indent=1)

    # ------------------------------------------------------------- table
    rows = [
        ("Hetionet, stored direction (Def. 1)", combined["hetionet"]["outgoing"]),
        ("Hetionet, incident (retrieval-realistic)", combined["hetionet"]["incident"]),
        ("PrimeKG, stored direction = incident", combined["primekg"]["outgoing"]),
    ]
    print("%-42s %9s %8s %7s %9s %8s %8s %8s" %
          ("model", "entities", "%amb", "d_mean", "slots", "prec", "median", "%<0.1"))
    for label, b in rows:
        a = b["all_types"]
        p = a["naive_precision"]
        print("%-42s %9d %7.1f%% %7.2f %9d %8.3f %8.3f %7.1f%%" %
              (label, a["entities"], 100 * a["ambiguous_fraction"], a["delta_mean"],
               p["query_slots"], p["mean"], p["median"], 100 * p["frac_below_0_1"]))
    print("\nqueryable entity types only:")
    for label, b in rows:
        q = b["queryable_only"]
        p = q["naive_precision"]
        print("%-42s %9d %7.1f%% %7s %9d %8.3f %8.3f %7.1f%%" %
              (label, q["entities"], 100 * q["ambiguous_fraction"], "-",
               p["query_slots"], p["mean"], p["median"], 100 * p["frac_below_0_1"]))

    print("\naligned entity types (stored-direction model):")
    print("%-18s %28s %28s" % ("", "Hetionet", "PrimeKG"))
    for name, hk, pk in ALIGNED:
        h = combined["hetionet"]["outgoing"]["by_entity_type"].get(hk, {})
        p = combined["primekg"]["outgoing"]["by_entity_type"].get(pk, {})
        print("%-18s  n=%-6s amb=%-6s prec=%-6s  n=%-6s amb=%-6s prec=%-6s" % (
            name, h.get("entities"), h.get("ambiguous_fraction"),
            h.get("naive_precision_mean"), p.get("entities"),
            p.get("ambiguous_fraction"), p.get("naive_precision_mean")))

    figure5(combined, het_out, pkg_out)
    return combined


def figure5(combined, het_out, pkg_out):
    """Two graphs side by side: risk prevalence, and the precision distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6),
                             gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    labels, hv, pv = [], [], []
    for name, hk, pk in ALIGNED:
        h = combined["hetionet"]["outgoing"]["by_entity_type"].get(hk)
        p = combined["primekg"]["outgoing"]["by_entity_type"].get(pk)
        if not h or not p:
            continue
        labels.append(name)
        hv.append(100 * h["ambiguous_fraction"])
        pv.append(100 * p["ambiguous_fraction"])
    y = range(len(labels))
    ax.barh([i + 0.2 for i in y], hv, height=0.36, color=NAVY, label="Hetionet")
    ax.barh([i - 0.2 for i in y], pv, height=0.36, color=ORANGE, label="PrimeKG")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Entities with two or more relation types (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("(a) Conflation risk, matched entity types", fontsize=10,
                 fontweight="bold", loc="left")

    ax = axes[1]
    hp = [p["precision"] for p in het_out]
    pp = [p["precision"] for p in pkg_out]
    bins = [i / 40 for i in range(41)]
    ax.hist(hp, bins=bins, density=True, histtype="step", lw=1.7, color=NAVY,
            label="Hetionet  mean %.3f  (n=%s)" % (statistics.mean(hp), format(len(hp), ",")))
    ax.hist(pp, bins=bins, density=True, histtype="step", lw=1.7, color=ORANGE,
            label="PrimeKG  mean %.3f  (n=%s)" % (statistics.mean(pp), format(len(pp), ",")))
    ax.axvline(0.350, color=DARKRED, lw=1.6, ls="--", label="11-edge study = 0.350")
    ax.set_xlabel("Fact precision of relation-agnostic traversal")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1.0)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("(b) Precision distribution, both graphs", fontsize=10,
                 fontweight="bold", loc="left")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig5_cross_graph.png"))
    plt.close(fig)
    print("\nwrote", os.path.join(FIGS, "fig5_cross_graph.png"))


if __name__ == "__main__":
    main()
