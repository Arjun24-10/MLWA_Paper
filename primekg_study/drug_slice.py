"""The motivating query, measured on both graphs.

Section 1 motivates the paper with a clinical question: asked what a drug treats, a
relation-agnostic retriever also returns what the drug is contraindicated for and
what side effects it causes.  This script measures that specific query rather than
the average over all relation slots.

For every drug carrying a therapeutic-indication edge it computes

  on_intent      |N(e, treats)| / |N(e)|,   the precision of the answer context
  contra_share   share of the retrieved context that is a contraindication
  adverse_share  share that is a side effect or adverse reaction
  unsafe_share   contra_share + adverse_share, the part of the context that
                 states a reason NOT to give the drug while the question asked
                 what to give it for

The last quantity is the one with clinical consequence: it is off-intent context
that inverts the polarity of the answer rather than merely diluting it.
"""
import gzip
import csv
import json
import os
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "census")
csv.field_size_limit(10 ** 7)

# Hetionet metaedge abbreviations
HET_TREATS = {"CtD"}                      # Compound treats Disease
HET_PALLIATES = {"CpD"}                   # Compound palliates Disease
HET_ADVERSE = {"CcSE"}                    # Compound causes Side Effect
HET_CONTRA = set()                        # Hetionet has no contraindication edge

PKG_TREATS = {"indication"}
PKG_CONTRA = {"contraindication"}
PKG_ADVERSE = {"drug_effect"}
PKG_OFFLABEL = {"off-label use"}


def hetionet_drugs():
    kinds = {}
    with open(os.path.join(HERE, "hetionet", "hetionet-v1.0-nodes.tsv"),
              encoding="utf-8") as fh:
        header = next(fh).rstrip("\n").split("\t")
        i_id, i_kind = header.index("id"), header.index("kind")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) > max(i_id, i_kind):
                kinds[p[i_id]] = p[i_kind]

    nbrs = defaultdict(lambda: defaultdict(set))
    with gzip.open(os.path.join(HERE, "hetionet", "hetionet-v1.0-edges.sif.gz"),
                   "rt", encoding="utf-8") as fh:
        header = next(fh)
        if not header.lower().startswith("source"):
            fh.seek(0)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                nbrs[p[0]][p[1]].add(p[2])
    return {e: m for e, m in nbrs.items() if kinds.get(e) == "Compound"}, kinds


def primekg_drugs():
    nbrs = defaultdict(lambda: defaultdict(set))
    kinds = {}
    with open(os.path.join(HERE, "primekg", "kg.csv"), newline="",
              encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        c = {n: i for i, n in enumerate(header)}
        ids = []
        for row in reader:
            xi, yi = int(row[c["x_index"]]), int(row[c["y_index"]])
            m = max(xi, yi)
            while len(ids) <= m:
                ids.append(len(ids))
            x, y = ids[xi], ids[yi]
            kinds.setdefault(x, row[c["x_type"]])
            kinds.setdefault(y, row[c["y_type"]])
            nbrs[x][row[c["relation"]]].add(y)
    return {e: m for e, m in nbrs.items() if kinds.get(e) == "drug"}, kinds


def analyse(name, drugs, treats, contra, adverse, extra_intent=()):
    """extra_intent: labels also counted as on-intent (e.g. palliates, off-label)."""
    intent = set(treats) | set(extra_intent)
    rows = []
    for e, rel_map in drugs.items():
        if not (intent & set(rel_map)):
            continue                      # no recorded indication, not this query
        reachable = set()
        for s in rel_map.values():
            reachable |= s
        n = len(reachable)
        on = set()
        for r in intent & set(rel_map):
            on |= rel_map[r]
        cset = set()
        for r in set(contra) & set(rel_map):
            cset |= rel_map[r]
        aset = set()
        for r in set(adverse) & set(rel_map):
            aset |= rel_map[r]
        rows.append({
            "delta": len(rel_map),
            "on_intent": len(on) / n,
            "contra_share": len(cset) / n,
            "adverse_share": len(aset) / n,
            "unsafe_share": len(cset | aset) / n,
            "ambiguous": len(rel_map) >= 2,
        })

    def m(key):
        v = [r[key] for r in rows]
        mean = statistics.mean(v)
        ci = 1.96 * statistics.pstdev(v) / (len(v) ** 0.5)
        return {"mean": round(mean, 4), "ci95": [round(mean - ci, 4), round(mean + ci, 4)],
                "median": round(statistics.median(v), 4)}

    # What actually crowds the answer out differs by graph, so report the mean share
    # of the retrieved context contributed by each relation type rather than only the
    # aggregate off-intent figure.
    share = defaultdict(float)
    for e, rel_map in drugs.items():
        if not (intent & set(rel_map)):
            continue
        reachable = set()
        for s in rel_map.values():
            reachable |= s
        n = len(reachable)
        for r, s in rel_map.items():
            share[r] += len(s) / n
    composition = {r: round(v / len(rows), 4)
                   for r, v in sorted(share.items(), key=lambda kv: -kv[1])}

    res = {
        "graph": name,
        "drugs_with_indication": len(rows),
        "ambiguous_fraction": round(sum(r["ambiguous"] for r in rows) / len(rows), 4),
        "delta_mean": round(statistics.mean(r["delta"] for r in rows), 3),
        "delta_max": max(r["delta"] for r in rows),
        "on_intent_precision": m("on_intent"),
        "contraindication_share": m("contra_share"),
        "adverse_share": m("adverse_share"),
        "unsafe_share": m("unsafe_share"),
        "frac_drugs_majority_off_intent":
            round(sum(1 for r in rows if r["on_intent"] < 0.5) / len(rows), 4),
        "frac_drugs_unsafe_exceeds_on_intent":
            round(sum(1 for r in rows if r["unsafe_share"] > r["on_intent"]) / len(rows), 4),
        "context_composition_by_relation": composition,
    }
    # The per-drug rows are kept so the intervals above can be recomputed by
    # resampling rather than by the normal approximation, which is unsafe on these
    # distributions: on_intent is bounded at zero, right skewed, and has a median far
    # below its mean.  bootstrap_pass.py consumes this.
    return res, rows


def main():
    het_drugs, _ = hetionet_drugs()
    het, het_rows = analyse("Hetionet v1.0", het_drugs, HET_TREATS, HET_CONTRA,
                            HET_ADVERSE, extra_intent=HET_PALLIATES)

    pkg_drugs, _ = primekg_drugs()
    pkg, pkg_rows = analyse("PrimeKG", pkg_drugs, PKG_TREATS, PKG_CONTRA, PKG_ADVERSE)
    pkg_loose, loose_rows = analyse("PrimeKG (off-label counted as on-intent)",
                                    pkg_drugs, PKG_TREATS, PKG_CONTRA, PKG_ADVERSE,
                                    extra_intent=PKG_OFFLABEL)

    out = {"hetionet": het, "primekg": pkg, "primekg_offlabel_on_intent": pkg_loose}
    with open(os.path.join(OUT, "drug_slice.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(OUT, "drug_rows.json"), "w") as fh:
        json.dump({"hetionet": het_rows, "primekg": pkg_rows,
                   "primekg_offlabel_on_intent": loose_rows}, fh)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
