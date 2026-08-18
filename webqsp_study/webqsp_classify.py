"""Relation classification on WebQSP: real questions, 276 relations, delta around 51.

The Hetionet classifier is trained and tested on questions this study wrote.  However
carefully the paraphrase families are held out, the phrasing distribution is still the
study's own.  WebQSP removes that objection: the questions are real search queries and
the official train and test splits are used as given, with no resampling.

The task is also much harder here.  Constraining the argmax to Rel(e) cuts a 276-way
problem down to roughly 51 candidates, where on Hetionet it cut 24 down to about 4.  If
entity-constrained selection only works when the candidate set is tiny, this is where it
will show.
"""
import json
import os
import statistics
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from classify import boot_ci, boot_ci_diff

HERE = os.path.dirname(os.path.abspath(__file__))
WQ = os.path.join(HERE, "webqsp")
OUT = os.path.join(HERE, "census")


def build():
    """Rebuild each kept question with its topic-entity adjacency."""
    with open(os.path.join(OUT, "webqsp_questions.json"), encoding="utf-8") as fh:
        kept = {r["id"]: r for r in json.load(fh)}

    data = []
    for fn in sorted(os.listdir(WQ)):
        if not fn.endswith(".parquet"):
            continue
        for r in pq.read_table(os.path.join(WQ, fn)).to_pylist():
            rec = kept.get(r["id"])
            if rec is None:
                continue
            e, model = rec["topic"], rec["model"]
            rel_map = defaultdict(set)
            for tri in r["graph"] or []:
                if len(tri) != 3:
                    continue
                s, rel, o = tri
                if s == e:
                    rel_map[rel].add(o)
                if model == "inc" and o == e:
                    rel_map[rel + "^-1"].add(s)
            if rec["gold_relation"] not in rel_map:
                continue
            data.append({
                "id": r["id"],
                "split": rec["split"],
                "question": r["question"].strip(),
                "topic": e,
                "gold": rec["gold_relation"],
                "adj": {k: sorted(v) for k, v in rel_map.items()},
                "naive_precision": rec["naive_precision"],
            })
    return data


def evaluate(data, train, test):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                          lowercase=True)
    X = vec.fit_transform([data[i]["question"] for i in train])
    y = [data[i]["gold"] for i in train]
    clf = LogisticRegression(max_iter=4000, C=4.0, random_state=0)
    clf.fit(X, y)

    proba = clf.predict_proba(vec.transform([data[i]["question"] for i in test]))
    order = {c: j for j, c in enumerate(clf.classes_)}

    rows = {"unconstrained": [], "constrained": []}
    for pos, i in enumerate(test):
        d = data[i]
        uncon = clf.classes_[proba[pos].argmax()]
        best, best_p = None, -1.0
        for c in d["adj"]:
            j = order.get(c)
            p = proba[pos, j] if j is not None else 0.0
            if p > best_p:
                best, best_p = c, p
        for arm, r_hat in (("unconstrained", uncon), ("constrained", best)):
            gold = set(d["adj"][d["gold"]])
            got = set(d["adj"].get(r_hat, []))
            hit = gold & got
            rows[arm].append({
                "correct": r_hat == d["gold"],
                "prec": len(hit) / len(got) if got else 0.0,
                "rec": len(hit) / len(gold) if gold else 0.0,
                "naive": d["naive_precision"],
                "empty": len(hit) == 0,
                "delta": len(d["adj"]),
            })

    out = {}
    for arm, rs in rows.items():
        prec = [r["prec"] for r in rs]
        naive = [r["naive"] for r in rs]
        out[arm] = {
            "n": len(rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "precision": round(statistics.mean(prec), 4),
            "precision_ci95": boot_ci(prec),
            "recall": round(statistics.mean(r["rec"] for r in rs), 4),
            "naive_precision": round(statistics.mean(naive), 4),
            "precision_gain": round(statistics.mean(prec) - statistics.mean(naive), 4),
            "precision_gain_ci95": boot_ci_diff(prec, naive),
            "empty_retrieval_rate": round(sum(r["empty"] for r in rs) / len(rs), 4),
        }

    by_delta = defaultdict(list)
    for r in rows["constrained"]:
        b = 1 if r["delta"] == 1 else 2 if r["delta"] <= 10 else 3 if r["delta"] <= 25 \
            else 4 if r["delta"] <= 50 else 5
        by_delta[b].append(r["correct"])
    names = {1: "1", 2: "2-10", 3: "11-25", 4: "26-50", 5: "51+"}
    out["constrained_accuracy_by_delta"] = {
        names[k]: [round(sum(v) / len(v), 4), len(v)] for k, v in sorted(by_delta.items())}
    return out


def stability(data, train, test, seeds=(0, 1, 2, 3, 4), keep=0.9):
    """Refit on 90% subsamples of the training split, five times.

    The headline number is the single fit on the official split used exactly as
    distributed, which is the right protocol for a public benchmark and is not something
    to average away.  What that single number does not show is whether it is stable, so
    this reports the spread across five 90% training subsamples alongside it.  A small
    standard deviation means the reported value is a property of the split rather than of
    one lucky fit; a large one would mean the headline needs an interval rather than a
    point.
    """
    rng_runs = []
    for s in seeds:
        rng = np.random.default_rng(s)
        sub = sorted(rng.choice(train, size=int(keep * len(train)), replace=False).tolist())
        r = evaluate(data, sub, test)
        rng_runs.append(r)

    out = {"seeds": list(seeds), "train_subsample": keep}
    for arm in ("unconstrained", "constrained"):
        for metric in ("accuracy", "precision", "empty_retrieval_rate"):
            v = [r[arm][metric] for r in rng_runs]
            out["%s_%s" % (arm, metric)] = {
                "mean": round(statistics.mean(v), 4),
                "sd": round(statistics.pstdev(v), 4),
                "min": round(min(v), 4),
                "max": round(max(v), 4),
            }
    return out


def main():
    data = build()
    train = [i for i, d in enumerate(data) if d["split"] in ("train", "validation")]
    test = [i for i, d in enumerate(data) if d["split"] == "test"]

    train_topics = {data[i]["topic"] for i in train}
    overlap = sum(1 for i in test if data[i]["topic"] in train_topics) / len(test)

    res = evaluate(data, train, test)
    res["stability"] = stability(data, train, test)
    res["questions"] = len(data)
    res["train"] = len(train)
    res["test"] = len(test)
    res["relations"] = len({d["gold"] for d in data})
    res["mean_candidates"] = round(statistics.mean(len(d["adj"]) for d in data), 2)
    res["test_topic_seen_in_train_fraction"] = round(overlap, 4)
    res["split"] = "official WebQSP train+validation vs test, used as distributed"

    with open(os.path.join(OUT, "webqsp_classifier.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("unconstrained", "constrained",
                                   "constrained_accuracy_by_delta")}, indent=1))
    for arm in ("unconstrained", "constrained"):
        a = res[arm]
        print("\n%-13s acc %.4f  prec %.4f %s  naive %.4f  gain %+.4f  empty %.4f"
              % (arm, a["accuracy"], a["precision"], a["precision_ci95"],
                 a["naive_precision"], a["precision_gain"], a["empty_retrieval_rate"]))
    print("\nconstrained accuracy by delta:",
          json.dumps(res["constrained_accuracy_by_delta"]))


if __name__ == "__main__":
    main()
