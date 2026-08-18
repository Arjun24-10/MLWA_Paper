"""Realistic retrieval baselines, and the rate at which the answer is evicted entirely.

The census measures precision over the whole 1-hop neighbourhood.  A reviewer will object,
correctly, that no deployed system dumps every neighbour into the prompt.  KAPING and its
descendants verbalise each triple into a sentence, embed it alongside the question, and
keep only the top k.  If that reranking already solves the problem then the paper has no
finding, so it has to be measured rather than assumed.

Four retrievers, all evaluated on the same queries so the comparison is paired:

  naive       all 1-hop triples in graph order, truncated to k
  kaping      all 1-hop triples ranked by cosine similarity to the question, top k
  oracle      only triples under the true relation, top k
  classifier  only triples under the predicted relation, top k

Two metrics:

  precision@k   share of the k retrieved triples that answer the intent
  eviction@k    share of queries for which NOT ONE of the k retrieved triples answers
                the intent

Eviction is the metric that matters.  Diluted context is an argument about whether the
model can ignore distractors.  An evicted answer is not in the prompt at all, so no
amount of model quality recovers it.
"""
import gzip
import json
import os
import statistics
from collections import defaultdict

import numpy as np

from classify import SEEDS, SUBSAMPLE, boot_ci, fit_predict, load, protocols, subsample
from templates import RELATION_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "hetionet")
OUT = os.path.join(HERE, "census")
CACHE = os.path.join(HERE, "emb_cache.npz")

KS = [5, 10, 20, 50]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 256


def node_names():
    names = {}
    with open(os.path.join(DATA, "hetionet-v1.0-nodes.tsv"), encoding="utf-8") as fh:
        header = next(fh).rstrip("\n").split("\t")
        i_id, i_name = header.index("id"), header.index("name")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) > max(i_id, i_name):
                names[p[i_id]] = p[i_name]
    return names


def verbalise(src_name, rel, tgt_name):
    """One triple as one sentence, the way KAPING-style pipelines build context."""
    phrase = RELATION_NAMES.get(rel, rel)
    return "%s : %s : %s" % (src_name, phrase, tgt_name)


def build_triples(entities, adj, names):
    """Per entity, the ordered triple list and a parallel array of relation labels."""
    per_entity = {}
    for e in entities:
        rel_map = adj[e]
        sents, rels, tgts = [], [], []
        en = names.get(e, e)
        for r, targets in sorted(rel_map.items()):
            for t in targets:
                sents.append(verbalise(en, r, names.get(t, t)))
                rels.append(r)
                tgts.append(t)
        per_entity[e] = {"sents": sents, "rels": rels, "tgts": tgts}
    return per_entity


def embed_all(per_entity, questions):
    """Embed every triple once and every question once, caching to disk."""
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        if int(z["n_tri"]) == sum(len(v["sents"]) for v in per_entity.values()) \
                and int(z["n_q"]) == len(questions):
            print("using cached embeddings", flush=True)
            return z["tri"], z["qs"]

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)

    flat, offsets = [], {}
    for e, v in per_entity.items():
        offsets[e] = (len(flat), len(flat) + len(v["sents"]))
        flat.extend(v["sents"])
    print("encoding %d triples and %d questions" % (len(flat), len(questions)),
          flush=True)
    tri = model.encode(flat, batch_size=BATCH, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)
    qs = model.encode(questions, batch_size=BATCH, normalize_embeddings=True,
                      show_progress_bar=False, convert_to_numpy=True)
    np.savez(CACHE, tri=tri, qs=qs, n_tri=len(flat), n_q=len(questions))
    return tri, qs


def score(order, rels, gold_rel, k):
    """Given a retrieval order, return (precision@k, hit count, denominator)."""
    take = order[:k]
    denom = len(take)
    if denom == 0:
        return 0.0, 0, 0
    hits = sum(1 for i in take if rels[i] == gold_rel)
    return hits / denom, hits, denom


def main():
    queries, adj = load()
    names = node_names()

    # Evaluate on the strict protocol test split so every arm, including the
    # classifier one, is scored on identical queries.
    protos = protocols(queries)
    tr_idx, te_idx = protos["strict"]

    test_entities = sorted({queries[i]["entity_id"] for i in te_idx})
    per_entity = build_triples(test_entities, adj, names)
    q_texts = [queries[i]["question"] for i in te_idx]

    flat_offsets = {}
    cursor = 0
    for e in test_entities:
        n = len(per_entity[e]["sents"])
        flat_offsets[e] = (cursor, cursor + n)
        cursor += n

    tri_emb, q_emb = embed_all(per_entity, q_texts)

    # classifier predictions for the same test queries, strict protocol, seed 0
    texts = [q["question"] for q in queries]
    y = [q["relation"] for q in queries]
    cands = [q["candidates"] for q in queries]
    sub = subsample(tr_idx, SUBSAMPLE, SEEDS[0])
    _, preds = fit_predict([texts[i] for i in sub], [y[i] for i in sub],
                           [texts[i] for i in te_idx], [cands[i] for i in te_idx],
                           sorted(set(y)), SEEDS[0])

    rng = np.random.default_rng(20260812)
    arms = ["naive", "kaping", "oracle", "classifier"]
    acc = {a: {k: {"prec": [], "evict": []} for k in KS} for a in arms}
    delta_evict = {a: defaultdict(list) for a in arms}

    for pos, qi in enumerate(te_idx):
        q = queries[qi]
        e = q["entity_id"]
        v = per_entity[e]
        rels = v["rels"]
        n = len(rels)
        if n == 0:
            continue
        lo, hi = flat_offsets[e]
        sims = tri_emb[lo:hi] @ q_emb[pos]

        gold = q["relation"]
        pred = preds[pos]

        naive_order = rng.permutation(n)
        kaping_order = np.argsort(-sims)
        oracle_idx = [i for i in range(n) if rels[i] == gold]
        pred_idx = [i for i in range(n) if rels[i] == pred]
        oracle_order = sorted(oracle_idx, key=lambda i: -sims[i])
        pred_order = sorted(pred_idx, key=lambda i: -sims[i])

        for arm, order in (("naive", naive_order), ("kaping", kaping_order),
                           ("oracle", oracle_order), ("classifier", pred_order)):
            for k in KS:
                p, hits, denom = score(list(order), rels, gold, k)
                acc[arm][k]["prec"].append(p)
                acc[arm][k]["evict"].append(1.0 if hits == 0 else 0.0)
                if k == 20:
                    delta_evict[arm][q["delta"]].append(1.0 if hits == 0 else 0.0)

    result = {
        "queries": len(te_idx),
        "entities": len(test_entities),
        "triples_embedded": cursor,
        "model": MODEL,
        "protocol": "strict (unseen phrasing, unseen entities)",
        "ks": KS,
        "arms": {},
    }
    for arm in arms:
        result["arms"][arm] = {}
        for k in KS:
            p = acc[arm][k]["prec"]
            ev = acc[arm][k]["evict"]
            result["arms"][arm]["k%d" % k] = {
                "precision": round(statistics.mean(p), 4),
                "precision_ci95": boot_ci(p),
                "eviction": round(statistics.mean(ev), 4),
                "eviction_ci95": boot_ci(ev),
            }
        result["arms"][arm]["eviction_at_20_by_delta"] = {
            str(d): [round(statistics.mean(v), 4), len(v)]
            for d, v in sorted(delta_evict[arm].items())}

    with open(os.path.join(OUT, "retrieval.json"), "w") as fh:
        json.dump(result, fh, indent=1)

    print("\n%-11s %s" % ("arm", "".join("  prec@%-3d evict@%-3d" % (k, k) for k in KS)))
    for arm in arms:
        row = "".join("   %.4f    %.4f" % (result["arms"][arm]["k%d" % k]["precision"],
                                           result["arms"][arm]["k%d" % k]["eviction"])
                      for k in KS)
        print("%-11s %s" % (arm, row))


if __name__ == "__main__":
    main()
