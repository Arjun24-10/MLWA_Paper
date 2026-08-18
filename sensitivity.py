"""Sensitivity of the census headline to the queryable-entity-type judgment call.

The census restricts attention to entity types a user plausibly asks questions about,
and excludes ontology annotation terms that exist to be edge targets: Side Effect,
Symptom, Pathway, Biological Process, Cellular Component and Molecular Function on
Hetionet, and the matching five on PrimeKG.  That choice is defensible but it is a
choice, and it is the one place in the study where a reviewer can reasonably ask
whether the headline number was selected rather than measured.

This script answers that by recomputing the headline under every reasonable alternative
definition and reporting the spread:

  all_types    no restriction at all, the most inclusive reading
  paper        the set the manuscript uses
  core_three   only the three types with an unambiguous question-answering use case,
               the most restrictive reading
  drop_<t>     the paper set with one type removed, one line per type, which shows
               whether any single type is carrying the result

A claim survives the analysis if it holds under all of them.  A claim that only holds
under `paper` is a claim the manuscript should not make.

Reads the per-slot dumps; recomputes nothing from the raw graphs.
"""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
CENSUS = os.path.join(HERE, "census")
PKG = os.path.join(HERE, "census_primekg")

GRAPHS = {
    "hetionet_stored": {
        "pairs": os.path.join(CENSUS, "pairs_outgoing.json"),
        "queryable": {"Compound", "Disease", "Gene", "Anatomy", "Pharmacologic Class"},
        "core": {"Compound", "Disease", "Gene"},
    },
    "hetionet_incident": {
        "pairs": os.path.join(CENSUS, "pairs_incident.json"),
        "queryable": {"Compound", "Disease", "Gene", "Anatomy", "Pharmacologic Class"},
        "core": {"Compound", "Disease", "Gene"},
    },
    "primekg_stored": {
        "pairs": os.path.join(PKG, "pairs_outgoing.json"),
        "queryable": {"drug", "disease", "gene/protein", "anatomy", "exposure"},
        "core": {"drug", "disease", "gene/protein"},
    },
}


def stats(rows):
    if not rows:
        return None
    v = sorted(r["precision"] for r in rows)
    n = len(v)
    return {
        "query_slots": n,
        "entities": len({r["id"] for r in rows}),
        "mean": round(statistics.mean(v), 4),
        "median": round(statistics.median(v), 4),
        "frac_below_0_5": round(sum(1 for p in v if p < 0.5) / n, 4),
        "frac_below_0_1": round(sum(1 for p in v if p < 0.1) / n, 4),
    }


def identity(rows):
    """Check mean naive precision against 1 / (mean relation degree).

    Sum over r in Rel(e) of |N_1(e,r)| equals |N_1(e)| exactly when no neighbour of e is
    reached under two different relation labels, so on a non-confluent entity the slot
    precisions sum to 1 no matter how the neighbours are distributed.  Averaging over all
    query slots then gives

        mean precision = (number of ambiguous entities) / (number of query slots)
                       = 1 / mean relation degree

    up to a correction for confluent entities, whose slots sum to slightly more than 1.

    This matters for three reasons.  It says the census headline is a property of the
    degree distribution alone, so it can be predicted from a degree histogram without
    computing any precision at all.  It explains why clustering by entity narrows rather
    than widens the interval.  And it is a check on the pipeline: a measured mean that
    drifts from 1 / mean degree by more than the confluence rate would mean a bug.
    """
    ents = {}
    for r in rows:
        ents.setdefault(r["id"], []).append(r["precision"])
    sums = [sum(v) for v in ents.values()]
    n_ent, n_slot = len(ents), len(rows)
    return {
        "ambiguous_entities": n_ent,
        "query_slots": n_slot,
        "mean_relation_degree_over_ambiguous": round(n_slot / n_ent, 4),
        "predicted_mean_precision": round(n_ent / n_slot, 4),
        "measured_mean_precision": round(statistics.mean(r["precision"] for r in rows), 4),
        "entities_whose_slots_sum_to_one": round(
            sum(1 for s in sums if abs(s - 1) < 1e-9) / n_ent, 4),
        "mean_slot_sum": round(statistics.mean(sums), 4),
    }


def main():
    report = {}
    for name, cfg in GRAPHS.items():
        if not os.path.exists(cfg["pairs"]):
            print("skip %s" % name)
            continue
        with open(cfg["pairs"], encoding="utf-8") as fh:
            rows = json.load(fh)
        present = sorted({r["kind"] for r in rows})
        q = cfg["queryable"]

        defs = {
            "all_types": set(present),
            "paper": q,
            "core_three": cfg["core"],
        }
        for t in sorted(q):
            if any(r["kind"] == t for r in rows):
                defs["drop_%s" % t] = q - {t}

        out = {"types_present_in_ambiguous_slots": present,
               "degree_identity": identity(rows), "definitions": {}}
        for label, keep in defs.items():
            out["definitions"][label] = stats([r for r in rows if r["kind"] in keep])

        means = [d["mean"] for d in out["definitions"].values() if d]
        out["mean_range_across_definitions"] = [round(min(means), 4), round(max(means), 4)]
        out["max_shift_from_paper_definition"] = round(
            max(abs(m - out["definitions"]["paper"]["mean"]) for m in means), 4)
        # The claim the manuscript actually rests on is that the majority of query
        # slots return a minority of on-intent context.  Check it holds everywhere.
        out["frac_below_0_5_holds_above_half_everywhere"] = all(
            d["frac_below_0_5"] > 0.5 for d in out["definitions"].values() if d)
        report[name] = out

        print("\n=== %s ===" % name)
        i = out["degree_identity"]
        print("  identity: 1/mean_degree = %.4f, measured mean = %.4f, "
              "slots sum to 1 on %.2f%% of entities"
              % (i["predicted_mean_precision"], i["measured_mean_precision"],
                 100 * i["entities_whose_slots_sum_to_one"]))
        for label, d in out["definitions"].items():
            print("  %-22s slots=%-7d mean=%.4f median=%.4f  <0.5=%.3f  <0.1=%.3f"
                  % (label, d["query_slots"], d["mean"], d["median"],
                     d["frac_below_0_5"], d["frac_below_0_1"]))
        print("  mean range %s, max shift from paper definition %.4f"
              % (out["mean_range_across_definitions"],
                 out["max_shift_from_paper_definition"]))
        del rows

    # What the census assumes, and what it costs.
    #
    # The census is annotation free because it averages over every (entity, relation)
    # slot, which is the same as assuming a question is equally likely to ask about any
    # relation the entity carries.  Real question distributions are not uniform.  WebQSP
    # is the one graph here with real questions attached, so it is the only place the
    # assumption can be priced.  Under sum-to-one, the expected precision of a uniformly
    # drawn relation on entity e is 1 / delta(e), so the counterfactual is computable
    # from the same rows.
    wq_path = os.path.join(CENSUS, "webqsp_questions.json")
    if os.path.exists(wq_path):
        with open(wq_path, encoding="utf-8") as fh:
            q = json.load(fh)
        asked = [r["gold_size"] / r["reachable"] for r in q]
        uniform = [1.0 / r["delta"] for r in q]
        wq = {
            "questions": len(q),
            "asked_relation_mean": round(statistics.mean(asked), 4),
            "asked_relation_median": round(statistics.median(asked), 4),
            "uniform_relation_mean": round(statistics.mean(uniform), 4),
            "uniform_relation_median": round(statistics.median(uniform), 4),
            "mean_ratio_asked_over_uniform": round(
                statistics.mean(asked) / statistics.mean(uniform), 3),
            "median_ratio_asked_over_uniform": round(
                statistics.median(asked) / statistics.median(uniform), 3),
        }
        report["webqsp_question_distribution"] = wq
        print("\n=== webqsp: what the uniform-slot assumption costs ===")
        print("  asked relation   mean %.4f  median %.4f"
              % (wq["asked_relation_mean"], wq["asked_relation_median"]))
        print("  uniform relation mean %.4f  median %.4f"
              % (wq["uniform_relation_mean"], wq["uniform_relation_median"]))
        print("  real questions ask about relations %.2fx richer than uniform at the "
              "mean, %.2fx poorer at the median"
              % (wq["mean_ratio_asked_over_uniform"],
                 1 / wq["median_ratio_asked_over_uniform"]))
        print("  so the uniform-slot census is pessimistic about the average query and "
              "optimistic about the typical one")

    with open(os.path.join(CENSUS, "sensitivity.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print("\nwrote", os.path.join(CENSUS, "sensitivity.json"))


if __name__ == "__main__":
    main()
