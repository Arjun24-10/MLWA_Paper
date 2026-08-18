"""Relation-degree census over PrimeKG, using the same core as the Hetionet run.

PrimeKG (Chandak, Huang & Zitnik, Scientific Data 2023) is the second graph in the
study.  It differs from Hetionet in three ways that matter here:

  * scale: 129,375 nodes and 4,050,249 undirected edges over 30 relation types,
    against Hetionet's 47,031 / 2,250,197 / 24;
  * storage: kg.csv contains 8,100,498 rows, every edge written once in each
    direction, so delta_out and delta_inc coincide.  Hetionet stores each edge
    once, so there the two models diverge.  The census records the reciprocation
    rate that establishes this rather than assuming it;
  * drug semantics: PrimeKG separates indication, contraindication and off-label
    use into distinct relation types on the same drug node, which is exactly the
    configuration Section 3 formalises and the 11-edge graph illustrates.

Node identity uses the integer x_index / y_index columns rather than the string
ids: at 8.1M rows the interned-integer adjacency is several times smaller than the
equivalent string one, and the indices are already a dense 0..n-1 labelling.
"""
import csv
import json
import os
import sys

from census_core import run_census

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "primekg")
OUT = os.path.join(HERE, "census_primekg")
KG = os.path.join(DATA, "kg.csv")

csv.field_size_limit(10 ** 7)

# Entity types a user actually poses questions about, chosen to mirror the Hetionet
# selection.  The five excluded types (effect/phenotype, biological_process,
# molecular_function, cellular_component, pathway) are ontology annotation terms
# that serve as edge targets rather than question subjects, matching the exclusion
# of Side Effect, Symptom, Biological Process, Cellular Component, Molecular
# Function and Pathway on Hetionet.  All-type figures are reported alongside so the
# choice can be audited.
QUERYABLE = {"drug", "disease", "gene/protein", "anatomy", "exposure"}


def main():
    if not os.path.exists(KG):
        sys.exit("missing %s" % KG)
    node_kind = {}

    def edges():
        # node_kind is filled as a side effect of the scan; run_census consumes the
        # iterator fully before it ever reads the map, so the map is complete by then
        with open(KG, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            col = {name: i for i, name in enumerate(header)}
            i_rel = col["relation"]
            i_xi, i_xt = col["x_index"], col["x_type"]
            i_yi, i_yt = col["y_index"], col["y_type"]
            ids = []
            for row in reader:
                xi, yi = int(row[i_xi]), int(row[i_yi])
                m = max(xi, yi)
                while len(ids) <= m:
                    ids.append(len(ids))
                x, y = ids[xi], ids[yi]
                if x not in node_kind:
                    node_kind[x] = row[i_xt]
                if y not in node_kind:
                    node_kind[y] = row[i_yt]
                yield x, row[i_rel], y

    report = run_census("PrimeKG", edges(), node_kind, OUT,
                        relation_types=30, save_pairs=True)
    report["nodes_total"] = len(node_kind)
    report["queryable_types"] = sorted(QUERYABLE)
    with open(os.path.join(OUT, "census.json"), "w") as fh:
        json.dump(report, fh, indent=1)

    print(json.dumps({k: v for k, v in report.items()
                      if not k.endswith("_definition")}, indent=1))
    for tag in ("outgoing", "incident"):
        d = report["%s_definition" % tag]
        print("\n--- %s ---" % tag)
        print(json.dumps({k: v for k, v in d.items()
                          if k not in ("by_entity_type", "delta_histogram")}, indent=1))
        print("by entity type:")
        for k, v in d["by_entity_type"].items():
            mark = "*" if k in QUERYABLE else " "
            pc = d["precision_census"]["by_entity_type"].get(k, {})
            print("  %s %-20s n=%-7d amb=%.4f  delta_mean=%.2f  prec_mean=%s prec_med=%s"
                  % (mark, k, v["entities"], v["ambiguous_fraction"], v["delta_mean"],
                     pc.get("naive_precision_mean"), pc.get("naive_precision_median")))


if __name__ == "__main__":
    main()
