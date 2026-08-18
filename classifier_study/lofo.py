"""Leave-one-paraphrase-family-out cross-validation.

The main run holds out two fixed families, `imperative` and `indirect`.  That is one
arbitrary split, and with a single template per (relation, family) it asks the model to
generalise from three phrasings to two.  Rotating the held-out family gives five
estimates instead of one, so the reported number is not an artefact of which phrasings
happened to be chosen as the test set.

Entities are held out at the same time, so every fold is the strict protocol: unseen
phrasing and unseen entity.
"""
import json
import os
import statistics
from collections import defaultdict

from classify import (SEEDS, SUBSAMPLE, downstream, fit_predict, load, subsample,
                      summarise)
from templates import FAMILIES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "census")


def main():
    queries, adj = load()
    texts = [q["question"] for q in queries]
    y = [q["relation"] for q in queries]
    cands = [q["candidates"] for q in queries]
    labels = sorted(set(y))

    folds = {}
    for held in FAMILIES:
        tr = [i for i, q in enumerate(queries)
              if q["family"] != held and q["entity_split"] == "train"]
        te = [i for i, q in enumerate(queries)
              if q["family"] == held and q["entity_split"] == "test"]
        runs = []
        for seed in SEEDS:
            sub = subsample(tr, SUBSAMPLE, seed)
            _, con = fit_predict([texts[i] for i in sub], [y[i] for i in sub],
                                 [texts[i] for i in te], [cands[i] for i in te],
                                 labels, seed)
            runs.append(summarise(downstream(queries, adj, te, con)))
        folds[held] = {
            "n": runs[0]["n"],
            "accuracy": round(statistics.mean(r["accuracy"] for r in runs), 4),
            "precision": round(statistics.mean(r["precision"] for r in runs), 4),
            "naive_precision": runs[0]["naive_precision"],
            "empty_retrieval_rate":
                round(statistics.mean(r["empty_retrieval_rate"] for r in runs), 4),
        }
        print("held out %-10s n=%-5d acc=%.4f prec=%.4f empty=%.4f"
              % (held, folds[held]["n"], folds[held]["accuracy"],
                 folds[held]["precision"], folds[held]["empty_retrieval_rate"]),
              flush=True)

    accs = [f["accuracy"] for f in folds.values()]
    precs = [f["precision"] for f in folds.values()]
    out = {
        "folds": folds,
        "accuracy_mean": round(statistics.mean(accs), 4),
        "accuracy_sd": round(statistics.pstdev(accs), 4),
        "accuracy_min": min(accs),
        "accuracy_max": max(accs),
        "precision_mean": round(statistics.mean(precs), 4),
        "precision_sd": round(statistics.pstdev(precs), 4),
        "naive_precision": folds[FAMILIES[0]]["naive_precision"],
        "note": "constrained arm only; every fold is unseen phrasing and unseen entity",
    }
    with open(os.path.join(OUT, "classifier_lofo.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nacross folds: accuracy %.4f sd %.4f (range %.4f to %.4f), precision %.4f"
          % (out["accuracy_mean"], out["accuracy_sd"], out["accuracy_min"],
             out["accuracy_max"], out["precision_mean"]))


if __name__ == "__main__":
    main()
