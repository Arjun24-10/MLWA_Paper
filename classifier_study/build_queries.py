"""Instantiate the templates over Hetionet to produce the query set.

Sampling is stratified by relation type so that no single relation dominates the
training signal, and the entity pool is split before questions are generated, so a
seed entity never appears on both sides of the split.  Without that, an entity name
memorised from training would leak the answer at test time.

Each query records everything the downstream steps need: the question text, the
seed entity, the gold relation, the paraphrase family, and the neighbour-set sizes
that determine naive and filtered precision.
"""
import gzip
import json
import os
import random
from collections import defaultdict

from templates import TEMPLATES, FAMILIES, HELD_OUT_DEFAULT

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "hetionet")
OUT = os.path.join(HERE, "queries")
os.makedirs(OUT, exist_ok=True)

SEED = 20260809
MAX_ENTITIES_PER_RELATION = 160
TEST_ENTITY_FRACTION = 0.35

QUERYABLE = {"Compound", "Disease", "Gene", "Anatomy", "Pharmacologic Class"}


def load_graph():
    kinds, names = {}, {}
    with open(os.path.join(DATA, "hetionet-v1.0-nodes.tsv"), encoding="utf-8") as fh:
        header = next(fh).rstrip("\n").split("\t")
        i_id, i_name, i_kind = (header.index("id"), header.index("name"),
                                header.index("kind"))
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) > max(i_id, i_name, i_kind):
                kinds[p[i_id]] = p[i_kind]
                names[p[i_id]] = p[i_name]

    nbrs = defaultdict(lambda: defaultdict(set))
    with gzip.open(os.path.join(DATA, "hetionet-v1.0-edges.sif.gz"), "rt",
                   encoding="utf-8") as fh:
        header = next(fh)
        if not header.lower().startswith("source"):
            fh.seek(0)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                nbrs[p[0]][p[1]].add(p[2])
    return kinds, names, nbrs


def main():
    rng = random.Random(SEED)
    kinds, names, nbrs = load_graph()

    # entities available per relation, restricted to queryable seed types
    by_relation = defaultdict(list)
    for e, rel_map in nbrs.items():
        if kinds.get(e) not in QUERYABLE:
            continue
        for r in rel_map:
            by_relation[r].append(e)

    # Split the entity pool once, globally, so an entity is either train or test
    # regardless of which relation it is sampled for.
    all_entities = sorted({e for v in by_relation.values() for e in v})
    rng.shuffle(all_entities)
    n_test = int(len(all_entities) * TEST_ENTITY_FRACTION)
    test_entities = set(all_entities[:n_test])

    queries = []
    per_relation_counts = {}
    for r, ents in sorted(by_relation.items()):
        if r not in TEMPLATES:
            continue
        ents = sorted(set(ents))
        rng.shuffle(ents)
        train_pool = [e for e in ents if e not in test_entities]
        test_pool = [e for e in ents if e in test_entities]
        keep_train = train_pool[:MAX_ENTITIES_PER_RELATION]
        keep_test = test_pool[:int(MAX_ENTITIES_PER_RELATION * TEST_ENTITY_FRACTION
                                   / (1 - TEST_ENTITY_FRACTION)) + 1]
        per_relation_counts[r] = {"train_entities": len(keep_train),
                                  "test_entities": len(keep_test),
                                  "available": len(ents)}
        for split, pool in (("train", keep_train), ("test", keep_test)):
            for e in pool:
                rel_map = nbrs[e]
                reachable = set()
                for s in rel_map.values():
                    reachable |= s
                for fam in FAMILIES:
                    for tpl in TEMPLATES[r][fam]:
                        queries.append({
                            "question": tpl.format(e=names.get(e, e)),
                            "entity_id": e,
                            "entity_name": names.get(e, e),
                            "entity_type": kinds.get(e),
                            "relation": r,
                            "family": fam,
                            "entity_split": split,
                            "delta": len(rel_map),
                            "candidates": sorted(rel_map),
                            "gold_size": len(rel_map[r]),
                            "reachable_size": len(reachable),
                            "naive_precision": len(rel_map[r]) / len(reachable),
                        })

    rng.shuffle(queries)
    with open(os.path.join(OUT, "queries.json"), "w", encoding="utf-8") as fh:
        json.dump(queries, fh, indent=0)

    # neighbour sets for the queries' entities, needed for end-to-end precision
    needed = {q["entity_id"] for q in queries}
    adj = {e: {r: sorted(s) for r, s in nbrs[e].items()} for e in needed}
    with open(os.path.join(OUT, "adjacency.json"), "w", encoding="utf-8") as fh:
        json.dump(adj, fh)

    amb = sum(1 for q in queries if q["delta"] >= 2)
    meta = {
        "seed": SEED,
        "queries": len(queries),
        "ambiguous_queries": amb,
        "ambiguous_fraction": round(amb / len(queries), 4),
        "entities": len(needed),
        "held_out_families": HELD_OUT_DEFAULT,
        "test_entity_fraction": TEST_ENTITY_FRACTION,
        "max_entities_per_relation": MAX_ENTITIES_PER_RELATION,
        "per_relation": per_relation_counts,
        "mean_naive_precision": round(
            sum(q["naive_precision"] for q in queries) / len(queries), 4),
        "mean_candidates": round(
            sum(len(q["candidates"]) for q in queries) / len(queries), 3),
    }
    with open(os.path.join(OUT, "queries_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "per_relation"}, indent=1))
    print("\nper relation:")
    for r, c in sorted(per_relation_counts.items()):
        print("  %-6s train=%-4d test=%-4d (available %d)"
              % (r, c["train_entities"], c["test_entities"], c["available"]))


if __name__ == "__main__":
    main()
