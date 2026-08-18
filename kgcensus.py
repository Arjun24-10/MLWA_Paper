"""kgcensus: estimate the precision ceiling of relation-agnostic retrieval on any graph.

Point this at a knowledge graph and it reports how much of what an entity-linked
retriever returns will actually answer the question, before you build anything.

    python kgcensus.py mygraph.csv --source head --relation rel --target tail
    python kgcensus.py edges.tsv --no-header --types nodes.tsv

It needs no questions, no annotations, no model and no API key.  The quantity it reports
is structural: for an entity e queried under relation r, a retriever that expands e
without regard to relation returns all of N_1(e), of which only N_1(e, r) answers the
intent, so

    precision_naive(e, r) = |N_1(e, r)| / |N_1(e)|

Averaged over the (entity, relation) slots of a graph, that is an upper bound on the
precision any relation-agnostic 1-hop retriever can achieve on it, and a lower bound on
how much relation-aware retrieval could buy.  Measured values on three public graphs, for
comparison with your own:

    Hetionet v1.0     0.235      87.2% of entities carry two or more relation types
    PrimeKG           0.285      49.6%
    Freebase (WebQSP) 0.046     100.0%,  on real questions

Read the output as a triage signal.  A high ambiguous fraction with low precision means
relation-agnostic retrieval will bury answers on your graph and relation typing is worth
building.  A low ambiguous fraction means it is not, and you should spend the effort
elsewhere.

One caveat the report cannot check for you.  Precision predicts how much damage naive
retrieval does; it does not predict how easily a classifier can undo it.  That depends on
whether your relation labels are semantically separable.  Freebase entities carry about
fifty relation types and a plain classifier still picks correctly 73% of the time,
because `people.person.place_of_birth` and `location.country.languages_spoken` are not
confusable.  Hetionet entities carry about four and the same classifier manages 64%,
because `upregulates` and `downregulates` are.  The `most_confusable_pairs` section is a
rough lexical proxy for this; it is a hint, not a measurement.
"""
import argparse
import csv
import gzip
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 7)


def opener(path):
    """Open plain or gzipped text, since published graphs ship both ways."""
    if path.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
    return open(path, newline="", encoding="utf-8", errors="replace")


def read_edges(path, cols, has_header, delimiter):
    """Yield (source, relation, target), resolving column names or indices."""
    with opener(path) as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        idx = None
        if has_header:
            header = next(reader)
            lookup = {name: i for i, name in enumerate(header)}
            try:
                idx = [lookup[c] if c in lookup else int(c) for c in cols]
            except (KeyError, ValueError):
                sys.exit("column %r not found in header %s" % (cols, header))
        else:
            try:
                idx = [int(c) for c in cols]
            except ValueError:
                sys.exit("--no-header requires numeric column indices, got %r" % (cols,))
        for row in reader:
            if len(row) > max(idx):
                yield row[idx[0]], row[idx[1]], row[idx[2]]


def read_types(path, delimiter):
    """Optional node -> type map, so the report can break results down by type."""
    kinds = {}
    with opener(path) as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        header = next(reader)
        lo = {n.lower(): i for i, n in enumerate(header)}
        i_id = lo.get("id", 0)
        i_kind = lo.get("kind", lo.get("type", 1))
        for row in reader:
            if len(row) > max(i_id, i_kind):
                kinds[row[i_id]] = row[i_kind]
    return kinds


def census(edges, kinds):
    out = defaultdict(lambda: defaultdict(set))
    n_rows = 0
    for s, r, t in edges:
        n_rows += 1
        out[s][r].add(t)

    reciprocated = distinct = 0
    for s, rel_map in out.items():
        for r, targets in rel_map.items():
            distinct += len(targets)
            for t in targets:
                back = out.get(t)
                if back is not None and s in back.get(r, ()):
                    reciprocated += 1
    both_ways = distinct and reciprocated > 0.95 * distinct

    # Two populations, because they answer different questions and differ a lot.
    # `slots` is every (entity, relation) pair on the graph, which is what a query
    # drawn uniformly at random would hit.  `amb_slots` is only the pairs on entities
    # carrying two or more relation types, which is the population where conflation is
    # possible at all: on a delta = 1 entity precision is 1.0 by Proposition 1, so
    # including those slots dilutes the number that matters.  Reporting only the first
    # understates the problem, reporting only the second overstates how often it bites.
    slots, amb_slots, deltas, confluent, ambiguous = [], [], [], 0, 0
    gn = []          # (gold, reachable) per slot, which is what the budget model needs
    by_type = defaultdict(list)
    by_relation = defaultdict(list)
    for e, rel_map in out.items():
        deltas.append(len(rel_map))
        reach, overlap = set(), False
        for s in rel_map.values():
            if reach & s:
                overlap = True
            reach |= s
        amb = len(rel_map) >= 2
        if amb:
            ambiguous += 1
            if overlap:
                confluent += 1
        kind = kinds.get(e, "?")
        for r, s in rel_map.items():
            p = len(s) / len(reach)
            slots.append(p)
            gn.append((len(s), len(reach)))
            if amb:
                amb_slots.append(p)
                by_type[kind].append(p)
                by_relation[r].append(p)

    slots.sort()
    amb_slots.sort()
    n = len(slots)
    na = len(amb_slots)
    rels = sorted({r for m in out.values() for r in m})
    rep = {
        "rows_read": n_rows,
        "distinct_edges": distinct,
        "entities_with_outgoing_edges": len(out),
        "relation_types": len(rels),
        "stores_both_directions": bool(both_ways),
        "ambiguous_entities": ambiguous,
        "ambiguous_fraction": round(ambiguous / len(out), 4) if out else None,
        "delta_mean": round(statistics.mean(deltas), 3),
        "delta_median": statistics.median(deltas),
        "delta_max": max(deltas),
        "delta_histogram": dict(sorted(Counter(deltas).items())[:25]),
        "query_slots": n,
        "naive_precision_mean": round(statistics.mean(slots), 4),
        "naive_precision_median": round(statistics.median(slots), 4),
        "naive_precision_p10": round(slots[int(0.10 * n)], 4),
        "naive_precision_p90": round(slots[int(0.90 * n)], 4),
        "frac_slots_below_0_5": round(sum(1 for p in slots if p < 0.5) / n, 4),
        "frac_slots_below_0_1": round(sum(1 for p in slots if p < 0.1) / n, 4),
        "ambiguous_query_slots": na,
        "naive_precision_mean_ambiguous_only":
            round(statistics.mean(amb_slots), 4) if na else None,
        "naive_precision_median_ambiguous_only":
            round(statistics.median(amb_slots), 4) if na else None,
        "frac_ambiguous_slots_below_0_1":
            round(sum(1 for p in amb_slots if p < 0.1) / na, 4) if na else None,
        "confluent_entities": confluent,
        "confluent_fraction": round(confluent / ambiguous, 4) if ambiguous else None,
        "by_entity_type": {
            k: {"query_slots": len(v),
                "naive_precision_mean": round(statistics.mean(v), 4)}
            for k, v in sorted(by_type.items()) if k != "?" or len(by_type) == 1},
        "worst_relations": dict(sorted(
            ((r, round(statistics.mean(v), 4)) for r, v in by_relation.items()),
            key=lambda kv: kv[1])[:10]),
        "most_confusable_pairs": lexically_close(rels),
        "context_budget": context_budget(gn),
    }
    if both_ways:
        rep["note_both_directions"] = (
            "this graph stores both directions of every edge, so the stored-direction "
            "count already reflects everything a retriever would pull in; do not add "
            "inverse labels on top of it")
    return rep


def p_evict(g, n, k):
    """Chance a context of k of the n neighbours contains none of the g that answer.

    With no signal separating the neighbours the draw is exchangeable, so this is the
    hypergeometric zero-hit term C(n-g, k) / C(n, k), evaluated through log gamma so the
    cost does not grow with k.
    """
    if g <= 0 or k <= 0:
        return 1.0
    if k > n - g:
        return 0.0
    return math.exp(math.lgamma(n - g + 1) - math.lgamma(n - g - k + 1)
                    - math.lgamma(n + 1) + math.lgamma(n - k + 1))


def context_budget(gn, targets=(0.10, 0.05, 0.01), ks=(5, 10, 20, 50, 100, 200, 500)):
    """How large a context this graph forces, and how often k triples lose the answer.

    Two numbers a team needs before choosing a retriever and a context size, neither of
    which requires a question set:

      predicted_eviction[k]  share of queries whose top-k context would contain no fact
                             answering the question, under relation-agnostic retrieval
      required_k[target]     the smallest k holding that share at or under target

    Precision is deliberately not a function of k here.  It cannot be: the expected share
    of on-intent context is g / n whatever k is, so enlarging the context buys recall and
    never buys precision.  If required_k comes back larger than the context you can
    afford, relation-aware retrieval is not an optimisation on this graph, it is the only
    option.
    """
    if not gn:
        return None
    mean = lambda k: sum(p_evict(g, n, k) for g, n in gn) / len(gn)
    out = {"predicted_eviction": {k: round(mean(k), 4) for k in ks}, "required_k": {}}
    hi_cap = max(n for _, n in gn)
    for t in targets:
        if mean(hi_cap) > t:
            out["required_k"]["%.2f" % t] = None
            continue
        lo, hi = 1, hi_cap
        while lo < hi:                      # eviction is monotone decreasing in k
            mid = (lo + hi) // 2
            if mean(mid) <= t:
                hi = mid
            else:
                lo = mid + 1
        out["required_k"]["%.2f" % t] = lo
    return out


def lexically_close(rels, limit=8):
    """Relation labels sharing most of their tokens, as a rough confusability hint."""
    def toks(r):
        return set(r.replace(".", " ").replace("_", " ").replace("-", " ").lower().split())

    scored = []
    for i in range(len(rels)):
        a = toks(rels[i])
        if not a:
            continue
        for j in range(i + 1, len(rels)):
            b = toks(rels[j])
            if not b:
                continue
            jac = len(a & b) / len(a | b)
            if jac >= 0.5:
                scored.append((round(jac, 3), rels[i], rels[j]))
    scored.sort(reverse=True)
    return ["%s | %s (%.2f)" % (a, b, s) for s, a, b in scored[:limit]]


def verdict(rep, affordable_k=100):
    """Triage, now decided by the budget rather than by precision alone.

    Precision says how diluted the context is.  The budget says whether dilution can be
    paid off with a bigger context window, which is the question that actually determines
    whether a team needs to build a relation classifier.  affordable_k is the largest
    context the caller is willing to send to the model, in triples; 100 is roughly 2,000
    tokens of verbalised graph, which is a normal budget for one retrieval call.
    """
    amb = rep["ambiguous_fraction"]
    prec = rep["naive_precision_mean_ambiguous_only"] or rep["naive_precision_mean"]
    budget = rep.get("context_budget") or {}
    k95 = (budget.get("required_k") or {}).get("0.05")

    if amb < 0.15:
        return ("Relation typing is probably not worth building for this graph. Most "
                "entities carry a single relation type, so relation-agnostic retrieval "
                "is already close to relation-filtered retrieval.")
    if k95 is None:
        return ("Relation-aware retrieval is required on this graph. No context size "
                "holds answer loss under 5 percent, so enlarging the context cannot fix "
                "this and a relation classifier is the only option.")
    if k95 > affordable_k:
        return ("Relation-aware retrieval is a precondition on this graph, not an "
                "optimisation. Holding answer loss under 5 percent would need about %d "
                "triples of context, beyond the %d you said you can afford, and that "
                "context would still be only %.1f percent on-intent. Filtering by "
                "relation reaches the same retention in a fraction of the context."
                % (k95, affordable_k, 100 * prec))
    if prec >= 0.5:
        return ("Relation ambiguity is present but mild. The answer is usually the "
                "majority of what gets retrieved, and about %d triples of context holds "
                "answer loss under 5 percent, so a reranker may be enough and a relation "
                "classifier may not pay for itself." % k95)
    return ("Relation-agnostic retrieval will dilute answers on this graph: the correct "
            "facts are a minority of retrieved context. It is survivable without a "
            "classifier if you can afford about %d triples of context, which holds "
            "answer loss under 5 percent, but every one of those triples is only %.1f "
            "percent likely to be on-intent." % (k95, 100 * prec))


def main():
    ap = argparse.ArgumentParser(
        description="Estimate the precision ceiling of relation-agnostic KG retrieval.")
    ap.add_argument("edges", help="CSV or TSV file of edges")
    ap.add_argument("--source", default="0")
    ap.add_argument("--relation", default="1")
    ap.add_argument("--target", default="2")
    ap.add_argument("--no-header", action="store_true")
    ap.add_argument("--delimiter", default=None, help="default: tab for .tsv, else comma")
    ap.add_argument("--types", help="optional node file with id and kind columns")
    ap.add_argument("--json", help="write the full report here")
    ap.add_argument("--affordable-k", type=int, default=100,
                    help="largest context you are willing to send, in triples "
                         "(default 100, roughly 2000 tokens); the verdict is judged "
                         "against it")
    args = ap.parse_args()

    # .gz is a container, not a format: strip it before guessing the delimiter
    stem = args.edges.lower()
    stem = stem[:-3] if stem.endswith(".gz") else stem
    delim = args.delimiter or ("\t" if stem.endswith((".tsv", ".sif")) else ",")
    kinds = read_types(args.types, delim) if args.types else {}
    edges = read_edges(args.edges, [args.source, args.relation, args.target],
                       not args.no_header, delim)
    rep = census(edges, kinds)

    print("\n%s" % os.path.basename(args.edges))
    print("-" * 60)
    print("entities with outgoing edges  %d" % rep["entities_with_outgoing_edges"])
    print("distinct edges                %d" % rep["distinct_edges"])
    print("relation types                %d" % rep["relation_types"])
    print("ambiguous entities            %d (%.1f%%)"
          % (rep["ambiguous_entities"], 100 * rep["ambiguous_fraction"]))
    print("relation degree               mean %.2f, median %s, max %d"
          % (rep["delta_mean"], rep["delta_median"], rep["delta_max"]))
    print()
    print("NAIVE PRECISION CEILING       %.4f  (median %.4f)"
          % (rep["naive_precision_mean"], rep["naive_precision_median"]))
    print("  over all query slots        %d" % rep["query_slots"])
    print("  restricted to ambiguous     %.4f  (median %.4f, %d slots)"
          % (rep["naive_precision_mean_ambiguous_only"],
             rep["naive_precision_median_ambiguous_only"],
             rep["ambiguous_query_slots"]))
    print("query slots below 0.5         %.1f%%" % (100 * rep["frac_slots_below_0_5"]))
    print("query slots below 0.1         %.1f%%" % (100 * rep["frac_slots_below_0_1"]))
    if rep["by_entity_type"] and list(rep["by_entity_type"]) != ["?"]:
        print("\nby entity type, ambiguous entities only:")
        for k, v in rep["by_entity_type"].items():
            print("  %-24s %.4f  (%d slots)" % (k, v["naive_precision_mean"],
                                                v["query_slots"]))
    print("\nlowest-precision relations:")
    for r, p in rep["worst_relations"].items():
        print("  %-40s %.4f" % (r[:40], p))
    if rep["most_confusable_pairs"]:
        print("\nlexically close relation pairs, a hint at classifier difficulty:")
        for s in rep["most_confusable_pairs"]:
            print("  %s" % s)
    b = rep.get("context_budget")
    if b:
        print("\nCONTEXT BUDGET THIS GRAPH FORCES")
        print("  chance the top-k context contains no answer at all:")
        print("    " + "   ".join("k=%d %.1f%%" % (k, 100 * v)
                                  for k, v in b["predicted_eviction"].items()))
        print("  context needed to hold that below:")
        for t, k in b["required_k"].items():
            pct = int(round(100 * float(t)))
            if k is None:
                print("    %2d%% of queries    unreachable at any k" % pct)
            else:
                print("    %2d%% of queries    k = %d triples (roughly %d tokens)"
                      % (pct, k, 20 * k))
        # Both populations again, and labelled, because the budget is computed over all
        # query slots while the verdict is judged on ambiguous ones.  Printing one number
        # unlabelled next to the other invites the reader to think they disagree.
        print("  note: precision does not improve with k. It is fixed by the graph at "
              "%.4f over all query slots, %.4f on ambiguous entities."
              % (rep["naive_precision_mean"],
                 rep["naive_precision_mean_ambiguous_only"]
                 or rep["naive_precision_mean"]))
    if "note_both_directions" in rep:
        print("\nnote: %s" % rep["note_both_directions"])
    print("\n%s" % verdict(rep, affordable_k=args.affordable_k))

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rep, fh, indent=1)
        print("\nfull report written to %s" % args.json)


if __name__ == "__main__":
    main()
