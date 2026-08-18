"""WebQSP: the census on a general-domain graph, with real questions.

Everything measured so far uses biomedical graphs and questions this study wrote itself.
Both are fair objections.  WebQSP answers them together: the questions are real search
queries typed by people, the graph is Freebase, and each row ships the 2-hop subgraph
around the topic entity, so no Freebase dump is needed.

The gold relation is not distributed with the data.  It is derived the way RoG and
GNN-RAG derive it, by looking for a relation that connects the topic entity directly to
an answer entity inside the shipped subgraph.  That is weak supervision and it is stated
as such: a question whose answer is two hops away has no 1-hop gold relation and is
excluded from the 1-hop analysis rather than forced into it.

Because the intent of every question is known, naive precision here is not an average
over hypothetical query slots.  It is the precision a relation-agnostic retriever would
actually deliver on questions people actually asked.
"""
import json
import os
import statistics
from collections import defaultdict

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
WQ = os.path.join(HERE, "webqsp")
OUT = os.path.join(HERE, "census")


def rows():
    for fn in sorted(os.listdir(WQ)):
        if not fn.endswith(".parquet"):
            continue
        split = fn.split("-")[0]
        t = pq.read_table(os.path.join(WQ, fn))
        for r in t.to_pylist():
            r["split"] = split
            yield r


def analyse(r):
    """Return a per-question record, or None if the question has no 1-hop gold."""
    answers = set(r["a_entity"] or [])
    topics = set(r["q_entity"] or [])
    if not answers or not topics:
        return None

    out = defaultdict(lambda: defaultdict(set))   # src -> rel -> targets
    inc = defaultdict(lambda: defaultdict(set))
    n_edges = 0
    for tri in r["graph"] or []:
        if len(tri) != 3:
            continue
        s, rel, o = tri
        n_edges += 1
        out[s][rel].add(o)
        inc[s][rel].add(o)
        inc[o][rel + "^-1"].add(s)

    # pick the (topic, relation) pair covering the most answers, one hop away
    best = None
    for e in topics:
        for model, nbrs in (("out", out), ("inc", inc)):
            for rel, targets in nbrs.get(e, {}).items():
                cov = len(targets & answers)
                if cov and (best is None or cov > best[0]):
                    best = (cov, e, rel, model)
    if best is None:
        return None

    cov, e, gold_rel, model = best
    nbrs = out if model == "out" else inc
    rel_map = nbrs[e]
    reachable = set()
    for s in rel_map.values():
        reachable |= s
    gold = rel_map[gold_rel]

    return {
        "id": r["id"],
        "split": r["split"],
        "question": r["question"],
        "topic": e,
        "gold_relation": gold_rel,
        "model": model,
        "delta": len(rel_map),
        "reachable": len(reachable),
        "gold_size": len(gold),
        "answers": len(answers),
        "answers_covered": cov,
        "naive_precision": len(gold) / len(reachable),
        "subgraph_edges": n_edges,
    }


def pct(vals, p):
    return round(sorted(vals)[max(0, min(len(vals) - 1, int(p * len(vals))))], 4)


def main():
    kept, dropped, total = [], 0, 0
    for r in rows():
        total += 1
        rec = analyse(r)
        if rec is None:
            dropped += 1
        else:
            kept.append(rec)

    prec = [k["naive_precision"] for k in kept]
    delta = [k["delta"] for k in kept]
    amb = [k for k in kept if k["delta"] >= 2]

    by_delta = defaultdict(list)
    for k in kept:
        by_delta[min(k["delta"], 50)].append(k["naive_precision"])

    result = {
        "graph": "Freebase (WebQSP 2-hop subgraphs)",
        "source": "rmanluo/RoG-webqsp",
        "questions_total": total,
        "questions_with_1hop_gold": len(kept),
        "questions_dropped_no_1hop_gold": dropped,
        "coverage": round(len(kept) / total, 4),
        "gold_relation_derivation":
            "relation connecting topic entity to the most answer entities in one hop; "
            "weak supervision, same procedure as RoG and GNN-RAG",
        "distinct_relations": len({k["gold_relation"] for k in kept}),
        "ambiguous_fraction": round(len(amb) / len(kept), 4),
        "delta_mean": round(statistics.mean(delta), 3),
        "delta_median": statistics.median(delta),
        "delta_p90": pct(delta, 0.9),
        "delta_max": max(delta),
        "reachable_mean": round(statistics.mean(k["reachable"] for k in kept), 1),
        "reachable_median": statistics.median(k["reachable"] for k in kept),
        "naive_precision_mean": round(statistics.mean(prec), 4),
        "naive_precision_median": round(statistics.median(prec), 4),
        "naive_precision_p10": pct(prec, 0.10),
        "naive_precision_p90": pct(prec, 0.90),
        "frac_below_0_5": round(sum(1 for p in prec if p < 0.5) / len(prec), 4),
        "frac_below_0_1": round(sum(1 for p in prec if p < 0.1) / len(prec), 4),
        "frac_below_0_01": round(sum(1 for p in prec if p < 0.01) / len(prec), 4),
        "subgraph_edges_mean": round(statistics.mean(k["subgraph_edges"] for k in kept), 1),
        "precision_by_delta_bucket": {},
    }
    for lo, hi in ((1, 1), (2, 5), (6, 10), (11, 25), (26, 50), (51, 10 ** 9)):
        v = [k["naive_precision"] for k in kept if lo <= k["delta"] <= hi]
        if v:
            label = "%d" % lo if lo == hi else ("%d-%d" % (lo, hi) if hi < 10 ** 9
                                                else "%d+" % lo)
            result["precision_by_delta_bucket"][label] = {
                "n": len(v), "precision": round(statistics.mean(v), 4)}

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "webqsp_census.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    with open(os.path.join(OUT, "webqsp_questions.json"), "w", encoding="utf-8") as fh:
        json.dump(kept, fh, indent=0)

    print(json.dumps({k: v for k, v in result.items()
                      if k != "precision_by_delta_bucket"}, indent=1))
    print("\nprecision by delta bucket:")
    for k, v in result["precision_by_delta_bucket"].items():
        print("  delta %-8s n=%-6d precision %.4f" % (k, v["n"], v["precision"]))


if __name__ == "__main__":
    main()
