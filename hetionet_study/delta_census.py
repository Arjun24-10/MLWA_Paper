"""Relation-degree census over Hetionet v1.0.

Answers, at real-knowledge-graph scale, the questions the 11-edge toy study in the
manuscript could only illustrate:

  Q1  What fraction of entities carry conflation risk, i.e. have relation degree
      delta(e) >= 2?  How does that vary by entity type?
  Q2  For those entities, what precision does relation-agnostic (naive) one-hop
      traversal achieve, under the closed-form expression of Section 3.3?
  Q3  How often do confluent paths occur, i.e. a neighbour reachable under more
      than one relation label?  Proposition 3 reasons about these but the toy
      graph contains none.

Two notions of relation degree are reported, because they differ on a real graph:

  delta_out(e)  distinct relation labels on edges directed out of e.  This is
                Definition 1 of the manuscript verbatim.
  delta_inc(e)  distinct relation labels on all edges incident to e, with an
                incoming edge counted as its own (inverse) label.  This is what an
                entity-linked KG-RAG retriever actually pulls into the prompt,
                since KAPING-style expansion collects every triple mentioning the
                seed entity regardless of stored direction.

Outputs a JSON summary plus the per-entity table used by the figures.
"""
import bz2
import gzip
import json
import os
import statistics
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "hetionet")
OUT = os.path.join(HERE, "census")
os.makedirs(OUT, exist_ok=True)

NODES = os.path.join(DATA, "hetionet-v1.0-nodes.tsv")
EDGES = os.path.join(DATA, "hetionet-v1.0-edges.sif.gz")
METAEDGES = os.path.join(DATA, "metaedges.tsv")


# --------------------------------------------------------------- load
def load_metaedges():
    """abbreviation -> (full name, directed?)"""
    meta = {}
    with open(METAEDGES, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            name, abbrev = parts[0], parts[1]
            meta[abbrev] = (name, ">" in abbrev)
    return meta


def load_nodes():
    """node id -> metanode (entity type)"""
    kind = {}
    with open(NODES, encoding="utf-8") as fh:
        header = next(fh).rstrip("\n").split("\t")
        i_id, i_kind = header.index("id"), header.index("kind")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) > max(i_id, i_kind):
                kind[p[i_id]] = p[i_kind]
    return kind


def load_edges():
    with gzip.open(EDGES, "rt", encoding="utf-8") as fh:
        header = next(fh)
        if not header.lower().startswith("source"):
            fh.seek(0)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                yield p[0], p[1], p[2]


# --------------------------------------------------------------- census
def main():
    meta = load_metaedges()
    node_kind = load_nodes()
    print("nodes: %d, metaedges: %d" % (len(node_kind), len(meta)))

    # neighbours[e][label] = set of neighbour ids
    out_nbrs = defaultdict(lambda: defaultdict(set))
    inc_nbrs = defaultdict(lambda: defaultdict(set))
    n_edges = 0
    for src, abbrev, tgt in load_edges():
        n_edges += 1
        out_nbrs[src][abbrev].add(tgt)
        inc_nbrs[src][abbrev].add(tgt)
        # an incoming edge is a distinct retrievable relation from the target's side
        inc_nbrs[tgt][abbrev + "^-1"].add(src)
    print("edges: %d" % n_edges)

    def summarize(nbrs, tag):
        rows = []
        for e, rel_map in nbrs.items():
            labels = list(rel_map)
            delta = len(labels)
            all_nbrs = set()
            for s in rel_map.values():
                all_nbrs |= s
            rows.append({
                "id": e,
                "kind": node_kind.get(e, "?"),
                "delta": delta,
                "n_nbrs": len(all_nbrs),
                "sum_by_label": sum(len(s) for s in rel_map.values()),
            })

        by_kind = defaultdict(lambda: {"n": 0, "amb": 0, "deltas": []})
        for r in rows:
            b = by_kind[r["kind"]]
            b["n"] += 1
            b["deltas"].append(r["delta"])
            if r["delta"] >= 2:
                b["amb"] += 1

        total = len(rows)
        amb = sum(1 for r in rows if r["delta"] >= 2)
        summary = {
            "entities_with_at_least_one_edge": total,
            "ambiguous_entities": amb,
            "ambiguous_fraction": round(amb / total, 4) if total else None,
            "delta_mean": round(statistics.mean(r["delta"] for r in rows), 3),
            "delta_median": statistics.median(r["delta"] for r in rows),
            "delta_max": max(r["delta"] for r in rows),
            "delta_histogram": dict(sorted(Counter(r["delta"] for r in rows).items())),
            "by_entity_type": {
                k: {
                    "entities": v["n"],
                    "ambiguous": v["amb"],
                    "ambiguous_fraction": round(v["amb"] / v["n"], 4),
                    "delta_mean": round(statistics.mean(v["deltas"]), 3),
                    "delta_max": max(v["deltas"]),
                }
                for k, v in sorted(by_kind.items())
            },
        }
        return rows, summary

    out_rows, out_summary = summarize(out_nbrs, "out")
    inc_rows, inc_summary = summarize(inc_nbrs, "inc")

    # ---------------- Q2: closed-form naive precision, one hop -----------
    def precision_census(nbrs):
        """precision_naive(e, r) = |N_1(e,r)| / |N_1(e)| for every ambiguous (e, r)."""
        per_pair = []
        confluent_entities = 0
        ambiguous_entities = 0
        for e, rel_map in nbrs.items():
            if len(rel_map) < 2:
                continue
            ambiguous_entities += 1
            all_nbrs = set()
            overlap = False
            seen = set()
            for s in rel_map.values():
                if seen & s:
                    overlap = True
                seen |= s
                all_nbrs |= s
            if overlap:
                confluent_entities += 1
            denom = len(all_nbrs)
            for label, s in rel_map.items():
                per_pair.append({
                    "id": e, "kind": node_kind.get(e, "?"), "relation": label,
                    "precision": len(s) / denom,
                    "gold": len(s), "reachable": denom,
                })
        return per_pair, ambiguous_entities, confluent_entities

    for tag, nbrs in (("outgoing", out_nbrs), ("incident", inc_nbrs)):
        pairs, n_amb, n_conf = precision_census(nbrs)
        precs = [p["precision"] for p in pairs]
        n = len(precs)
        mean = statistics.mean(precs)
        sd = statistics.pstdev(precs)
        ci = 1.96 * sd / (n ** 0.5)
        res = {
            "query_slots": n,
            "ambiguous_entities": n_amb,
            "confluent_entities": n_conf,
            "confluent_fraction": round(n_conf / n_amb, 4) if n_amb else None,
            "naive_precision_mean": round(mean, 4),
            "naive_precision_ci95": [round(mean - ci, 4), round(mean + ci, 4)],
            "naive_precision_median": round(statistics.median(precs), 4),
            "naive_precision_p10": round(sorted(precs)[int(0.10 * n)], 4),
            "naive_precision_p90": round(sorted(precs)[int(0.90 * n)], 4),
            "leakage_rate_mean": 1.0,
            "by_entity_type": {},
        }
        by_kind = defaultdict(list)
        for p in pairs:
            by_kind[p["kind"]].append(p["precision"])
        for k, v in sorted(by_kind.items()):
            res["by_entity_type"][k] = {
                "query_slots": len(v),
                "naive_precision_mean": round(statistics.mean(v), 4),
                "naive_precision_median": round(statistics.median(v), 4),
            }
        if tag == "outgoing":
            out_summary["precision_census"] = res
        else:
            inc_summary["precision_census"] = res
        with open(os.path.join(OUT, "pairs_%s.json" % tag), "w") as fh:
            json.dump(pairs, fh)

    report = {
        "graph": "Hetionet v1.0",
        "nodes_total": len(node_kind),
        "edges_total": n_edges,
        "relation_types": len(meta),
        "outgoing_definition": out_summary,
        "incident_definition": inc_summary,
    }
    with open(os.path.join(OUT, "hetionet_census.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("outgoing_definition", "incident_definition")}, indent=1))
    print("\n--- outgoing (Definition 1 verbatim) ---")
    print(json.dumps({k: v for k, v in out_summary.items()
                      if k != "by_entity_type"}, indent=1)[:1400])
    print("\n--- incident (what KG-RAG actually retrieves) ---")
    print(json.dumps({k: v for k, v in inc_summary.items()
                      if k != "by_entity_type"}, indent=1)[:1400])
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
