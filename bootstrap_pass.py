"""Replace the normal-approximation intervals in the census sections with resampling.

Three separate problems with the intervals originally reported for Sections 2 to 4 of
RESULTS.md, in increasing order of how much a reviewer would care:

1. The normal approximation is wrong for this statistic.  Naive precision is bounded
   in [0, 1], heavily right skewed, and on several slices its median sits at a third
   of its mean.  A +/- 1.96 sigma / sqrt(n) interval on such a distribution is not the
   interval it claims to be.  Fixed here by percentile bootstrap, 10,000 resamples.

2. No interval at all was reported for the medians, the quantiles, or the "fraction of
   slots below 0.1" figures, which are the numbers the discussion actually leans on.
   Fixed here.

3. The bigger one: query slots are not independent observations.  A gene carrying seven
   relation types contributes seven slots that share a denominator |N_1(e)|, so they are
   correlated and the honest unit of resampling is the entity, not the slot.

   The sign of that correlation is worth stating, because it is not the one clustering
   arguments usually assume.  Slots on the same entity compete for a fixed denominator:
   sum over r of |N_1(e,r)| equals |N_1(e)| whenever no neighbour is reached by two
   relations, so an entity's slot precisions sum to exactly 1.  The correlation is
   negative, not positive.  Measured, the design effect is 0.71 on Hetionet, so the
   slot-level interval there was conservative rather than optimistic.  On WebQSP, where
   a cluster is a topic entity recurring across separate questions and no sum-to-one
   constraint applies, it is 1.74 and the slot-level interval genuinely was too narrow.
   Reporting the clustered interval is right in both cases.  Assuming its direction in
   advance would have been wrong in one of them.

So two intervals are computed for every mean:

  slot-level    resample slots with replacement.  This is what the manuscript
                previously implied, reported here for comparison only.
  entity-level  resample entities with replacement and take all of the slots of every
                entity drawn.  This is the primary interval.  The ratio of the two
                widths is reported as the design effect, so the direction and size of
                the correction are visible rather than buried.

Medians and quantiles are bootstrapped at the slot level only.  A clustered bootstrap
of a median needs the resampled slot vector materialised rather than summarised, and at
225,058 slots by 10,000 resamples that is not worth the memory for a number that is
already reported as descriptive.  The restriction is stated in the output.

Reads the per-slot dumps the census scripts already wrote; recomputes nothing, so any
disagreement with Sections 2 to 4 would be a bug here and not a change of measurement.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CENSUS = os.path.join(HERE, "census")
PKG = os.path.join(HERE, "census_primekg")

N_BOOT = 10000
SEED = 20260812
CELLS = 2 * 10 ** 7  # resample cells materialised at once, so peak memory is bounded
                     # by the cell budget rather than by the size of the slice


def chunk_for(n):
    return max(1, min(N_BOOT, CELLS // max(n, 1)))


def pct(v, lo=2.5, hi=97.5):
    return [round(float(np.percentile(v, lo)), 4), round(float(np.percentile(v, hi)), 4)]


def slot_bootstrap(x, rng, stats=("mean", "median")):
    """Percentile bootstrap over independent slots."""
    n = len(x)
    out = {s: np.empty(N_BOOT) for s in stats}
    step = chunk_for(n)
    done = 0
    while done < N_BOOT:
        m = min(step, N_BOOT - done)
        idx = rng.integers(0, n, size=(m, n))
        sample = x[idx]
        if "mean" in out:
            out["mean"][done:done + m] = sample.mean(axis=1)
        if "median" in out:
            out["median"][done:done + m] = np.median(sample, axis=1)
        done += m
        del sample, idx
    return out


def cluster_bootstrap_mean(sums, counts, rng):
    """Resample entities, not slots.

    The mean over a resampled set of entities is sum(sums[i]) / sum(counts[i]), so the
    slots never have to be materialised: only the per-entity sum and slot count do.
    This is exact, not an approximation of the clustered bootstrap.
    """
    n = len(sums)
    out = np.empty(N_BOOT)
    step = chunk_for(n)
    done = 0
    while done < N_BOOT:
        m = min(step, N_BOOT - done)
        idx = rng.integers(0, n, size=(m, n))
        out[done:done + m] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        done += m
        del idx
    return out


def frac_below_ci(x, thresh, rng):
    """Bootstrap the 'fraction of slots below t' statistics, at slot level."""
    ind = (x < thresh).astype(np.float64)
    n = len(ind)
    out = np.empty(N_BOOT)
    step = chunk_for(n)
    done = 0
    while done < N_BOOT:
        m = min(step, N_BOOT - done)
        idx = rng.integers(0, n, size=(m, n))
        out[done:done + m] = ind[idx].mean(axis=1)
        done += m
        del idx
    return out


def analyse(name, precisions, entity_ids, rng, thresholds=(0.5, 0.1)):
    x = np.asarray(precisions, dtype=np.float64)
    n = len(x)

    # per-entity sums and slot counts, for the clustered arm
    uniq, inv = np.unique(np.asarray(entity_ids), return_inverse=True)
    sums = np.bincount(inv, weights=x)
    counts = np.bincount(inv).astype(np.float64)

    slot = slot_bootstrap(x, rng)
    clus = cluster_bootstrap_mean(sums, counts, rng)

    slot_ci = pct(slot["mean"])
    clus_ci = pct(clus)
    w_slot = slot_ci[1] - slot_ci[0]
    w_clus = clus_ci[1] - clus_ci[0]

    res = {
        "slice": name,
        "n_slots": n,
        "n_entities": int(len(uniq)),
        "slots_per_entity": round(n / len(uniq), 3),
        "mean": round(float(x.mean()), 4),
        "ci95_entity_clustered": clus_ci,
        "ci95_slot_level": slot_ci,
        # >1 means the slot-level interval was too narrow by this factor
        "design_effect_width_ratio": round(w_clus / w_slot, 2) if w_slot else None,
        "median": round(float(np.median(x)), 4),
        "ci95_median_slot_level": pct(slot["median"]),
        "p10": round(float(np.percentile(x, 10)), 4),
        "p90": round(float(np.percentile(x, 90)), 4),
    }
    for t in thresholds:
        key = "frac_below_%s" % str(t).replace(".", "_")
        b = frac_below_ci(x, t, rng)
        res[key] = round(float((x < t).mean()), 4)
        res[key + "_ci95_slot_level"] = pct(b)
    return res


def by_type(rows, rng, key_kind="kind", key_prec="precision", key_id="id"):
    kinds = sorted({r[key_kind] for r in rows})
    out = {}
    for k in kinds:
        sub = [r for r in rows if r[key_kind] == k]
        if len(sub) < 30:
            continue
        out[k] = analyse(k, [r[key_prec] for r in sub], [r[key_id] for r in sub], rng)
    return out


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    rng = np.random.default_rng(SEED)
    report = {
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "method": "percentile bootstrap; primary interval resamples entities "
                  "(clusters), comparison interval resamples slots; medians and "
                  "threshold fractions are slot level only",
        "slices": {},
    }

    jobs = [
        ("hetionet_stored", os.path.join(CENSUS, "pairs_outgoing.json")),
        ("hetionet_incident", os.path.join(CENSUS, "pairs_incident.json")),
        ("primekg_stored", os.path.join(PKG, "pairs_outgoing.json")),
    ]
    for name, path in jobs:
        if not os.path.exists(path):
            print("skip %s: %s missing" % (name, path))
            continue
        rows = load(path)
        print("%s: %d slots" % (name, len(rows)))
        report["slices"][name] = analyse(
            name, [r["precision"] for r in rows], [r["id"] for r in rows], rng)
        report["slices"][name]["by_entity_type"] = by_type(rows, rng)
        del rows

    # WebQSP is one slot per question, so entity clustering is only meaningful when a
    # topic entity recurs across questions.  It does recur, so the same treatment applies.
    wq_path = os.path.join(CENSUS, "webqsp_questions.json")
    if os.path.exists(wq_path):
        q = load(wq_path)
        prec = [r["gold_size"] / r["reachable"] for r in q]
        print("webqsp: %d questions" % len(q))
        report["slices"]["webqsp"] = analyse(
            "webqsp", prec, [r["topic"] for r in q], rng, thresholds=(0.5, 0.1, 0.01))

    # The drug slice, where the headline clinical numbers live.
    dr_path = os.path.join(CENSUS, "drug_rows.json")
    if os.path.exists(dr_path):
        dr = load(dr_path)
        for g, rows in dr.items():
            ids = list(range(len(rows)))       # one row per drug, no clustering needed
            for field in ("on_intent", "unsafe_share", "adverse_share",
                          "contra_share"):
                vals = [r[field] for r in rows]
                if not any(vals):
                    continue
                key = "drug_%s_%s" % (g, field)
                print("%s: %d drugs" % (key, len(rows)))
                report["slices"][key] = analyse(key, vals, ids, rng,
                                                thresholds=(0.5, 0.1))
    else:
        print("drug_rows.json not ready, drug slice skipped")

    with open(os.path.join(CENSUS, "bootstrap_ci.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print("wrote", os.path.join(CENSUS, "bootstrap_ci.json"))

    for k, v in report["slices"].items():
        if "by_entity_type" in v or k.startswith(("hetionet", "primekg", "webqsp")):
            print("%-28s mean %.4f  entity CI %s  slot CI %s  deff %s"
                  % (k, v["mean"], v["ci95_entity_clustered"], v["ci95_slot_level"],
                     v["design_effect_width_ratio"]))


if __name__ == "__main__":
    sys.exit(main())
