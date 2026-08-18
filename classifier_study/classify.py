"""Relation-intent classification at scale, and what it buys downstream.

The manuscript currently reports a filtered precision of 1.000, which is definitional:
gold is defined as N_1(e, r*), so filtering to r* recovers it exactly.  That number says
what naive traversal loses, not what a system can recover.  This script measures what a
system actually recovers, by predicting the relation from the question text and then
filtering on the prediction.

Four evaluation protocols are run, in decreasing order of difficulty:

  strict        unseen phrasings AND unseen entities
  family        unseen phrasings, entities may have been seen
  entity        unseen entities, phrasings were seen
  random        a plain random split, reported only as a control

The gap between `random` and `strict` is the inflation a random split hides.  Reporting
it is the point: a paper that quotes only the random-split number is measuring template
identification, not relation understanding.

Two prediction arms:

  unconstrained   argmax over all 24 relation types
  constrained     argmax restricted to Rel(e), the relations the seed entity actually has

Constraining cannot pick a relation the entity lacks, so it removes the easy errors and
leaves the semantically confusable ones.  That makes it the harder-looking but more
honest arm, and it is what a deployed system would do.

Downstream, each prediction is turned back into a retrieval:

  F = N_1(e, r_hat),  G = N_1(e, r*)
  precision = |F & G| / |F|,  recall = |F & G| / |G|

compared against naive traversal on the same queries, which returns all of N_1(e) and so
has recall 1 by construction and precision |G| / |N_1(e)|.  Reporting both sides is what
makes the comparison fair: filtering does not dominate naive, it trades recall for
precision, and when the classifier is wrong it loses both.
"""
import json
import os
import random
import statistics
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from templates import CONFUSABLE_GROUPS, HELD_OUT_DEFAULT

HERE = os.path.dirname(os.path.abspath(__file__))
QDIR = os.path.join(HERE, "queries")
OUT = os.path.join(HERE, "census")

SEEDS = [0, 1, 2, 3, 4]
SUBSAMPLE = 0.9          # each seed trains on 90% of the training pool
BOOTSTRAP = 10000
MASK_TOKEN = "[ENTITY]"


# ---------------------------------------------------------------- data

def load():
    with open(os.path.join(QDIR, "queries.json"), encoding="utf-8") as fh:
        queries = json.load(fh)
    with open(os.path.join(QDIR, "adjacency.json"), encoding="utf-8") as fh:
        adj = json.load(fh)
    return queries, adj


def mask(q):
    """Remove the entity name from the question text.

    Templates embed the entity name, so a model can in principle memorise
    name -> relation instead of learning phrasing.  Held-out entities already block
    that, but the masked run isolates the effect so it can be reported rather than
    assumed away.
    """
    return q["question"].replace(q["entity_name"], MASK_TOKEN)


def protocols(queries):
    """Return {name: (train_idx, test_idx)} for the four evaluation protocols."""
    held = set(HELD_OUT_DEFAULT)
    seen_fam = [i for i, q in enumerate(queries) if q["family"] not in held]
    heldout_fam = [i for i, q in enumerate(queries) if q["family"] in held]
    train_ent = [i for i, q in enumerate(queries) if q["entity_split"] == "train"]
    test_ent = [i for i, q in enumerate(queries) if q["entity_split"] == "test"]

    s_seen, s_held = set(seen_fam), set(heldout_fam)
    s_tr, s_te = set(train_ent), set(test_ent)

    rng = random.Random(20260810)
    order = list(range(len(queries)))
    rng.shuffle(order)
    cut = int(len(order) * 0.65)

    return {
        "strict": (sorted(s_seen & s_tr), sorted(s_held & s_te)),
        "family": (sorted(s_seen), sorted(s_held)),
        "entity": (sorted(s_tr), sorted(s_te)),
        "random": (sorted(order[:cut]), sorted(order[cut:])),
    }


# ---------------------------------------------------------------- model

def fit_predict(train_txt, train_y, test_txt, test_cands, labels, seed):
    """Train one model and return (unconstrained preds, constrained preds)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                          lowercase=True)
    X = vec.fit_transform(train_txt)
    clf = LogisticRegression(max_iter=3000, C=4.0, random_state=seed)
    clf.fit(X, train_y)

    Xt = vec.transform(test_txt)
    proba = clf.predict_proba(Xt)
    order = {c: j for j, c in enumerate(clf.classes_)}

    uncon = [clf.classes_[j] for j in proba.argmax(axis=1)]
    con = []
    for i, cands in enumerate(test_cands):
        # argmax restricted to Rel(e); a relation the entity does not have cannot win
        best, best_p = None, -1.0
        for c in cands:
            j = order.get(c)
            p = proba[i, j] if j is not None else 0.0
            if p > best_p:
                best, best_p = c, p
        con.append(best if best is not None else uncon[i])
    return uncon, con


def subsample(idx, frac, seed):
    rng = random.Random(seed)
    keep = idx[:]
    rng.shuffle(keep)
    return sorted(keep[:int(len(keep) * frac)])


# ---------------------------------------------------------------- downstream

def downstream(queries, adj, test_idx, preds):
    """Turn predictions into retrievals and score them against naive traversal."""
    rows = []
    for i, r_hat in zip(test_idx, preds):
        q = queries[i]
        rel_map = adj[q["entity_id"]]
        gold = set(rel_map[q["relation"]])
        got = set(rel_map.get(r_hat, []))
        hit = gold & got
        reach = set()
        for s in rel_map.values():
            reach |= set(s)
        rows.append({
            "correct": r_hat == q["relation"],
            "prec": len(hit) / len(got) if got else 0.0,
            "rec": len(hit) / len(gold) if gold else 0.0,
            "naive_prec": len(gold) / len(reach),
            "naive_rec": 1.0,
            "empty": len(hit) == 0,
            "delta": q["delta"],
            "etype": q["entity_type"],
        })
    return rows


def boot_ci(values, n=BOOTSTRAP, seed=7):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n, len(a)))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def boot_ci_diff(a, b, n=BOOTSTRAP, seed=7):
    """Paired bootstrap on the difference a - b, over the same query indices."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return [round(float(np.percentile(d, 2.5)), 4),
            round(float(np.percentile(d, 97.5)), 4)]


def summarise(rows):
    prec = [r["prec"] for r in rows]
    naive = [r["naive_prec"] for r in rows]
    return {
        "n": len(rows),
        "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
        "precision": round(statistics.mean(prec), 4),
        "precision_ci95": boot_ci(prec),
        "recall": round(statistics.mean(r["rec"] for r in rows), 4),
        "naive_precision": round(statistics.mean(naive), 4),
        "naive_precision_ci95": boot_ci(naive),
        "precision_gain": round(statistics.mean(prec) - statistics.mean(naive), 4),
        "precision_gain_ci95": boot_ci_diff(prec, naive),
        "empty_retrieval_rate": round(sum(r["empty"] for r in rows) / len(rows), 4),
    }


# ---------------------------------------------------------------- run

def run_protocol(name, queries, adj, tr_idx, te_idx, labels, masked):
    texts = [mask(q) if masked else q["question"] for q in queries]
    y = [q["relation"] for q in queries]
    cands = [q["candidates"] for q in queries]

    per_seed = {"unconstrained": [], "constrained": []}
    last = {}
    for seed in SEEDS:
        sub = subsample(tr_idx, SUBSAMPLE, seed)
        uncon, con = fit_predict([texts[i] for i in sub], [y[i] for i in sub],
                                 [texts[i] for i in te_idx],
                                 [cands[i] for i in te_idx], labels, seed)
        for arm, preds in (("unconstrained", uncon), ("constrained", con)):
            rows = downstream(queries, adj, te_idx, preds)
            per_seed[arm].append(summarise(rows))
            last[arm] = (preds, rows)

    out = {}
    for arm, runs in per_seed.items():
        agg = {}
        for key in ("accuracy", "precision", "recall", "naive_precision",
                    "precision_gain", "empty_retrieval_rate"):
            vals = [r[key] for r in runs]
            agg[key] = round(statistics.mean(vals), 4)
            agg[key + "_sd"] = round(statistics.pstdev(vals), 4)
        agg["n"] = runs[0]["n"]
        agg["precision_ci95"] = runs[0]["precision_ci95"]
        agg["precision_gain_ci95"] = runs[0]["precision_gain_ci95"]
        preds, rows = last[arm]
        agg["macro_f1"] = round(
            f1_score([queries[i]["relation"] for i in te_idx], preds,
                     average="macro", zero_division=0), 4)
        out[arm] = agg

    # where the constrained arm fails, broken out by degree and by entity type
    preds, rows = last["constrained"]
    by_delta, by_type = defaultdict(list), defaultdict(list)
    for r in rows:
        by_delta[r["delta"]].append(r["correct"])
        by_type[r["etype"]].append(r["correct"])
    out["constrained_accuracy_by_delta"] = {
        str(k): [round(sum(v) / len(v), 4), len(v)] for k, v in sorted(by_delta.items())}
    out["constrained_accuracy_by_entity_type"] = {
        k: [round(sum(v) / len(v), 4), len(v)] for k, v in sorted(by_type.items())}

    # confusion inside the semantically confusable groups defined a priori
    gold = [queries[i]["relation"] for i in te_idx]
    conf = defaultdict(int)
    for g, p in zip(gold, preds):
        if g != p:
            for grp in CONFUSABLE_GROUPS:
                if g in grp and p in grp:
                    conf["%s->%s" % (g, p)] += 1
                    break
    total_err = sum(1 for g, p in zip(gold, preds) if g != p)
    out["errors_total"] = total_err
    out["errors_within_confusable_group"] = sum(conf.values())
    out["errors_within_confusable_fraction"] = (
        round(sum(conf.values()) / total_err, 4) if total_err else 0.0)
    out["top_confusions"] = dict(sorted(conf.items(), key=lambda kv: -kv[1])[:12])
    return out


def main():
    queries, adj = load()
    labels = sorted({q["relation"] for q in queries})
    protos = protocols(queries)

    result = {
        "queries": len(queries),
        "entities": len({q["entity_id"] for q in queries}),
        "relations": len(labels),
        "seeds": SEEDS,
        "train_subsample": SUBSAMPLE,
        "held_out_families": HELD_OUT_DEFAULT,
        "protocols": {},
    }
    for name, (tr, te) in protos.items():
        for masked in (False, True):
            tag = name + ("_masked" if masked else "")
            print("running %-16s train=%-6d test=%-6d" % (tag, len(tr), len(te)),
                  flush=True)
            result["protocols"][tag] = run_protocol(name, queries, adj, tr, te,
                                                    labels, masked)
            result["protocols"][tag]["train_queries"] = len(tr)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "classifier.json"), "w") as fh:
        json.dump(result, fh, indent=1)

    print("\n%-16s %-14s %8s %8s %8s %8s %8s" %
          ("protocol", "arm", "acc", "prec", "naive", "gain", "empty"))
    for tag, r in result["protocols"].items():
        for arm in ("unconstrained", "constrained"):
            a = r[arm]
            print("%-16s %-14s %8.4f %8.4f %8.4f %+8.4f %8.4f" %
                  (tag, arm, a["accuracy"], a["precision"], a["naive_precision"],
                   a["precision_gain"], a["empty_retrieval_rate"]))


if __name__ == "__main__":
    main()
