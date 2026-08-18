"""The context budget a knowledge graph forces, computed before anything is built.

This is the prescriptive half of the study.  Everything up to here measures what
relation-agnostic retrieval does on a graph.  This asks the question a practitioner
actually has, which is what it would take to make it work anyway, and answers it in
closed form from the graph alone.

The derivation.  Under relation-agnostic one-hop retrieval the context is k triples drawn
from the |N_1(e)| = n neighbours of the seed entity, with no signal distinguishing them,
so the draw is exchangeable.  Of those n neighbours, g = |N_1(e,r)| answer the question.
The probability that none of the g survives into a context of size k is the hypergeometric
zero-hit term

    P(evict | k, g, n) = C(n - g, k) / C(n, k)
                       = prod_{i = 0}^{k - 1} (n - g - i) / (n - i)

which is exactly 0 once k > n - g.  Both g and n come from the census, so this needs no
questions, no labels and no model, in the same way the precision census does not.

Three things follow, and the third is the one worth publishing.

1. Expected precision is g / n regardless of k.  Enlarging the context buys recall and
   never buys precision.  The measured naive arm is flat in k to within 0.002, which is
   this statement observed rather than assumed.

2. Inverting P gives k*(target), the smallest context that holds answer eviction under a
   chosen rate.  That is a deployment parameter a team currently guesses.

3. k* is not always attainable.  On a graph where the mean seed entity reaches hundreds
   of neighbours under dozens of relations, the k* that would retain the answer is larger
   than any context worth paying for.  On such a graph relation selection is not an
   optimisation, it is a precondition, and the census says so before a line of retrieval
   code is written.

Validation is paired rather than asserted: the same strict test split that `retrieve.py`
measured is scored here by prediction, and the two are compared per k.
"""
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
CENSUS = os.path.join(HERE, "census")
PKG = os.path.join(HERE, "census_primekg")
QUERIES = os.path.join(HERE, "queries")

# Targets are stated as the share of queries that may lose the answer entirely.
TARGETS = (0.10, 0.05, 0.01)

# Rough tokens per verbalised triple, "head : relation : tail".  Used only to translate
# a triple count into something a practitioner can compare against a context window; the
# triple counts themselves are the result and do not depend on it.
TOKENS_PER_TRIPLE = 20


def p_evict(g, n, k):
    """Probability that a context of k of the n neighbours contains none of the g gold.

    C(n-g, k) / C(n, k) evaluated through log gamma rather than by multiplying k ratios,
    so the cost is constant in k.  That matters: the search for k* runs this across
    225,058 slots at candidate k in the thousands, and the naive product form makes the
    PrimeKG pass take hours instead of seconds.
    """
    if g <= 0:
        return 1.0
    if k <= 0:
        return 1.0
    if k > n - g:
        return 0.0
    return math.exp(math.lgamma(n - g + 1) - math.lgamma(n - g - k + 1)
                    - math.lgamma(n + 1) + math.lgamma(n - k + 1))


def eviction_curve(pairs, ks):
    """Mean predicted eviction over a query set, per k."""
    return {k: statistics.mean(p_evict(g, n, k) for g, n in pairs) for k in ks}


def required_k(pairs, target, k_max=None):
    """Smallest k holding predicted eviction at or under target.

    Monotone in k, so this bisects rather than scanning.  k_max defaults to the largest
    neighbourhood in the set, at which eviction is 0 by construction.
    """
    hi = k_max or max(n for _, n in pairs)
    if statistics.mean(p_evict(g, n, hi) for g, n in pairs) > target:
        return None
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if statistics.mean(p_evict(g, n, mid) for g, n in pairs) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def summarise(name, pairs, ks=(5, 10, 20, 50, 100, 200, 500, 1000)):
    n_all = [n for _, n in pairs]
    res = {
        "queries": len(pairs),
        "reachable_mean": round(statistics.mean(n_all), 1),
        "reachable_median": statistics.median(n_all),
        "reachable_max": max(n_all),
        "expected_precision": round(statistics.mean(g / n for g, n in pairs), 4),
        "predicted_eviction": {k: round(v, 4)
                               for k, v in eviction_curve(pairs, ks).items()},
        "required_k": {},
    }
    for t in TARGETS:
        k = required_k(pairs, t)
        res["required_k"]["%.2f" % t] = {
            "triples": k,
            "approx_tokens": None if k is None else k * TOKENS_PER_TRIPLE,
        }
    return res


def validate_hetionet():
    """Predicted against measured, on the identical strict test split."""
    import sys
    sys.path.insert(0, HERE)
    from classify import load, protocols

    queries, _adj = load()
    splits = protocols(queries)
    _, test = splits["strict"]
    pairs = [(queries[i]["gold_size"], queries[i]["reachable_size"]) for i in test]

    with open(os.path.join(CENSUS, "retrieval.json"), encoding="utf-8") as fh:
        measured = json.load(fh)

    ks = measured["ks"]
    pred = eviction_curve(pairs, ks)
    rows = []
    for k in ks:
        m = measured["arms"]["naive"]["k%d" % k]
        rows.append({
            "k": k,
            "predicted_eviction": round(pred[k], 4),
            "measured_eviction": m["eviction"],
            "measured_ci95": m["eviction_ci95"],
            "inside_ci": m["eviction_ci95"][0] <= pred[k] <= m["eviction_ci95"][1],
            "measured_precision": m["precision"],
            "predicted_precision": round(
                statistics.mean(g / n for g, n in pairs), 4),
            "kaping_eviction": measured["arms"]["kaping"]["k%d" % k]["eviction"],
        })
    return {"queries": len(pairs), "split": measured["protocol"], "per_k": rows}


def main():
    report = {
        "model": "hypergeometric zero-hit: P(evict) = C(n-g, k) / C(n, k)",
        "tokens_per_triple_assumed": TOKENS_PER_TRIPLE,
        "targets": list(TARGETS),
    }

    # --- validation, paired against the measured naive arm -------------------------
    val = validate_hetionet()
    report["validation_hetionet"] = val
    print("=== validation: predicted vs measured, Hetionet strict split, %d queries ==="
          % val["queries"])
    print("   k   predicted   measured   95%% CI              inside   kaping")
    for r in val["per_k"]:
        print("  %3d    %.4f     %.4f    [%.4f, %.4f]   %-5s    %.4f"
              % (r["k"], r["predicted_eviction"], r["measured_eviction"],
                 r["measured_ci95"][0], r["measured_ci95"][1],
                 "yes" if r["inside_ci"] else "NO", r["kaping_eviction"]))
    print("  precision: predicted %.4f, measured %.4f at every k"
          % (val["per_k"][0]["predicted_precision"], val["per_k"][0]["measured_precision"]))

    # --- the budget each graph forces, from the census alone -----------------------
    sources = []

    with open(os.path.join(CENSUS, "pairs_outgoing.json"), encoding="utf-8") as fh:
        rows = json.load(fh)
    sources.append(("Hetionet", [(r["gold"], r["reachable"]) for r in rows]))
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append((r["gold"], r["reachable"]))
    del rows

    with open(os.path.join(PKG, "pairs_outgoing.json"), encoding="utf-8") as fh:
        rows = json.load(fh)
    sources.append(("PrimeKG", [(r["gold"], r["reachable"]) for r in rows]))
    del rows

    with open(os.path.join(CENSUS, "webqsp_questions.json"), encoding="utf-8") as fh:
        q = json.load(fh)
    sources.append(("WebQSP", [(r["gold_size"], r["reachable"]) for r in q]))

    report["graphs"] = {}
    print("\n=== context budget forced by each graph, computed from structure alone ===")
    for name, pairs in sources:
        s = summarise(name, pairs)
        report["graphs"][name] = s
        print("\n%s: %d slots, reachable mean %.1f median %d max %d, precision %.4f"
              % (name, s["queries"], s["reachable_mean"], s["reachable_median"],
                 s["reachable_max"], s["expected_precision"]))
        print("  predicted eviction: " + "  ".join(
            "k=%d %.3f" % (k, v) for k, v in s["predicted_eviction"].items()))
        for t, d in s["required_k"].items():
            print("  to hold eviction under %s of queries: k = %s triples (~%s tokens)"
                  % (t, d["triples"], d["approx_tokens"]))

    # --- per entity type on Hetionet, since the budget is not uniform --------------
    report["hetionet_by_entity_type"] = {}
    print("\n=== Hetionet, budget by entity type ===")
    for kind, pairs in sorted(by_kind.items()):
        if len(pairs) < 100:
            continue
        s = summarise(kind, pairs, ks=(20, 50))
        report["hetionet_by_entity_type"][kind] = s
        print("  %-12s n=%-6d k*(5%%) = %-6s k*(1%%) = %-6s"
              % (kind, s["queries"], s["required_k"]["0.05"]["triples"],
                 s["required_k"]["0.01"]["triples"]))

    with open(os.path.join(CENSUS, "budget.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print("\nwrote", os.path.join(CENSUS, "budget.json"))


if __name__ == "__main__":
    main()
