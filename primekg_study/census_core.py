"""Graph-agnostic relation-degree census.

Factored out of the Hetionet-specific script so that every knowledge graph in the
study is measured by identical code.  A caller supplies an edge iterator and a
node -> entity-type map; everything downstream is shared.

Two notions of relation degree are computed, because they differ on a real graph:

  delta_out(e)  distinct relation labels on edges directed out of e.  This is
                Definition 1 of the manuscript verbatim.
  delta_inc(e)  distinct relation labels on all edges incident to e, with an
                incoming edge counted as its own (inverse) label.  This is what an
                entity-linked KG-RAG retriever actually pulls into the prompt,
                since KAPING-style expansion collects every triple mentioning the
                seed entity regardless of stored direction.

On a graph that already stores both directions of every edge (PrimeKG does, Hetionet
does not) the two models coincide, so the report records the symmetry check that
tells the two cases apart.
"""
import json
import os
import statistics
from collections import defaultdict, Counter


def build_adjacency(edge_iter):
    """Consume (src, label, tgt) triples into the two neighbour views.

    Returns (out_nbrs, inc_nbrs, n_edges, n_reciprocated) where a reciprocated edge
    is one whose mirror (tgt, label, src) is also stored.
    """
    out_nbrs = defaultdict(lambda: defaultdict(set))
    inc_nbrs = defaultdict(lambda: defaultdict(set))
    n_edges = 0
    for src, label, tgt in edge_iter:
        n_edges += 1
        out_nbrs[src][label].add(tgt)
        inc_nbrs[src][label].add(tgt)
        # an incoming edge is a distinct retrievable relation from the target's side
        inc_nbrs[tgt][label + "^-1"].add(src)

    # Reciprocation is read back off the adjacency rather than a second edge set:
    # on an 8M-edge graph the auxiliary set costs more memory than the graph.
    # Counted over distinct (src, label, tgt), so it is unaffected by duplicate rows.
    reciprocated = 0
    distinct = 0
    for src, rel_map in out_nbrs.items():
        for label, targets in rel_map.items():
            distinct += len(targets)
            for tgt in targets:
                back = out_nbrs.get(tgt)
                if back is not None and src in back.get(label, ()):
                    reciprocated += 1
    return out_nbrs, inc_nbrs, n_edges, reciprocated, distinct


def degree_summary(nbrs, node_kind):
    rows = []
    for e, rel_map in nbrs.items():
        all_nbrs = set()
        for s in rel_map.values():
            all_nbrs |= s
        rows.append({"kind": node_kind.get(e, "?"), "delta": len(rel_map),
                     "n_nbrs": len(all_nbrs)})

    by_kind = defaultdict(lambda: {"n": 0, "amb": 0, "deltas": []})
    for r in rows:
        b = by_kind[r["kind"]]
        b["n"] += 1
        b["deltas"].append(r["delta"])
        if r["delta"] >= 2:
            b["amb"] += 1

    total = len(rows)
    amb = sum(1 for r in rows if r["delta"] >= 2)
    return {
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


def precision_census(nbrs, node_kind):
    """precision_naive(e, r) = |N_1(e,r)| / |N_1(e)| for every ambiguous (e, r).

    Also counts confluent entities: those with a neighbour reachable under more
    than one relation label.  Proposition 3 reasons about these.
    """
    per_pair = []
    confluent = 0
    ambiguous = 0
    for e, rel_map in nbrs.items():
        if len(rel_map) < 2:
            continue
        ambiguous += 1
        all_nbrs = set()
        overlap = False
        for s in rel_map.values():
            if all_nbrs & s:
                overlap = True
            all_nbrs |= s
        if overlap:
            confluent += 1
        denom = len(all_nbrs)
        kind = node_kind.get(e, "?")
        for label, s in rel_map.items():
            per_pair.append({"id": e, "kind": kind, "relation": label,
                             "precision": len(s) / denom,
                             "gold": len(s), "reachable": denom})
    return per_pair, ambiguous, confluent


def precision_stats(pairs, ambiguous, confluent):
    precs = sorted(p["precision"] for p in pairs)
    n = len(precs)
    mean = statistics.mean(precs)
    ci = 1.96 * statistics.pstdev(precs) / (n ** 0.5)
    res = {
        "query_slots": n,
        "ambiguous_entities": ambiguous,
        "confluent_entities": confluent,
        "confluent_fraction": round(confluent / ambiguous, 4) if ambiguous else None,
        "naive_precision_mean": round(mean, 4),
        "naive_precision_ci95": [round(mean - ci, 4), round(mean + ci, 4)],
        "naive_precision_median": round(statistics.median(precs), 4),
        "naive_precision_p10": round(precs[int(0.10 * n)], 4),
        "naive_precision_p90": round(precs[int(0.90 * n)], 4),
        "frac_slots_below_0_5": round(sum(1 for p in precs if p < 0.5) / n, 4),
        "frac_slots_below_0_1": round(sum(1 for p in precs if p < 0.1) / n, 4),
        # leakage is 1.0 tautologically under naive traversal (Proposition 2)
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
    return res


def run_census(name, edge_iter, node_kind, outdir, relation_types=None,
               nodes_total=None, save_pairs=True):
    os.makedirs(outdir, exist_ok=True)
    out_nbrs, inc_nbrs, n_edges, reciprocated, distinct = build_adjacency(edge_iter)
    print("%s: %d rows, %d distinct edges, %d reciprocated (%.1f%% of distinct)"
          % (name, n_edges, distinct, reciprocated, 100.0 * reciprocated / distinct))

    report = {
        "graph": name,
        "nodes_total": nodes_total if nodes_total is not None else len(node_kind),
        "edge_rows_read": n_edges,
        "edges_distinct": distinct,
        "edges_reciprocated": reciprocated,
        "stores_both_directions": reciprocated > 0.95 * distinct,
        "relation_types": relation_types,
    }

    for tag, nbrs in (("outgoing", out_nbrs), ("incident", inc_nbrs)):
        # On a graph that stores both directions of every edge, the stored-direction
        # view already contains every incident triple, so augmenting it with inverse
        # labels gives each node both r and r^-1 and forces delta >= 2 for every node
        # with any edge at all.  That is an artefact of the file format, not a
        # property of the graph, so the model is recorded as degenerate and its
        # numbers are not reported.
        if tag == "incident" and report["stores_both_directions"]:
            report["incident_definition"] = {
                "degenerate": True,
                "reason": "graph stores both directions of every edge, so the "
                          "stored-direction model is already the incident model; "
                          "adding inverse labels would force delta >= 2 everywhere",
            }
            continue
        summary = degree_summary(nbrs, node_kind)
        pairs, amb, conf = precision_census(nbrs, node_kind)
        summary["precision_census"] = precision_stats(pairs, amb, conf)
        report["%s_definition" % tag] = summary
        if save_pairs:
            with open(os.path.join(outdir, "pairs_%s.json" % tag), "w") as fh:
                json.dump(pairs, fh)

    with open(os.path.join(outdir, "census.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    return report
