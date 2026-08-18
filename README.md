# Relation-type conflation in knowledge-graph-augmented retrieval

Code, result files and the census tool for:

> Krishnakumar, A., & Bagavathi Sivakumar, P. How much context does a knowledge graph
> force? Measuring relation-type conflation in KG-RAG and predicting the retrieval budget
> it implies. Submitted to *Machine Learning with Applications*.
> DOI: [ARCHIVE DOI TO BE INSERTED]

Entity-linked retrieval over a knowledge graph returns every fact attached to the seed
entity, including the facts that answer a different question than the one asked. This
repository measures how much of the retrieved context that accounts for, on three graphs,
and computes the smallest context a graph admits at a chosen rate of answer loss. The
measurement needs no question set, no labels and no language model, so it runs on any
edge list before a retrieval system exists.

## Verify the paper without downloading anything

Every number quoted in the manuscript is checked against the stored result files:

```
python reproduce.py --check
```

This reads the JSON in the four study directories and asserts each value against the
manifest at the top of `reproduce.py`. It runs in about a second, needs no dependencies
beyond the standard library, and needs none of the raw graphs. Expected output ends with:

```
39 checked, 0 failed, 0 not yet produced
```

The manifest is the contract. Every number in the paper appears there with the JSON path
it came from, so a value that drifts between a rerun and the text fails loudly rather
than silently.

## Run the census on your own graph

`kgcensus.py` is a single-file, dependency-free reimplementation of the census. It is
written against the definitions in the paper rather than adapted from the study code,
which makes it an independent check on the study; run on Hetionet it reproduces the
census exactly, including every per-entity-type value.

```
python kgcensus.py mygraph.csv --source head --relation rel --target tail
python kgcensus.py edges.tsv --no-header --types nodes.tsv
```

It reports the relation-degree distribution, the naive precision ceiling, the per-entity-
type breakdown, the relations with the lowest precision, the predicted eviction curve, and
the context budget k*(t) at three tolerances. Given a context size you can afford, it
returns a verdict: that relation typing is probably not worth building, that the graph is
survivable without a classifier at that context size, or that relation selection is a
precondition because no affordable context holds answer loss to the target.

## Reproduce from the raw graphs

```
pip install -r requirements.txt
```

Then download the three graphs. None are redistributed here; each carries its own licence
and terms, which you should read at the source.

| Graph | Files needed | Where |
|---|---|---|
| Hetionet v1.0 | `hetionet-v1.0-nodes.tsv`, `hetionet-v1.0-edges.sif.gz`, `metaedges.tsv` | `hetio/hetionet`, under `hetnet/tsv/` |
| PrimeKG | `kg.csv` | Harvard Dataverse |
| Freebase via WebQSP | the `.parquet` split files | HuggingFace `rmanluo/RoG-webqsp` |

Put them in a single directory and link it into the three study directories that read raw
data:

```
mkdir data/hetionet data/primekg data/webqsp     # place the files
python setup_data.py --data data
```

`setup_data.py` creates directory links, or copies if your platform refuses links. Then:

```
python reproduce.py --all       # every stage in dependency order, then the check
python reproduce.py --list      # which stages have outputs
python reproduce.py --stage retrieval --force
```

Stages skip themselves when their output exists, so an interrupted run resumes. The
sentence-embedding stage dominates the runtime and takes hours on CPU; the census stages
are minutes.

## Where each number in the paper comes from

| Paper | Produced by | Result file |
|---|---|---|
| Table 1, census over three graphs | `hetionet_study/delta_census.py`, `primekg_study/primekg_census.py`, `webqsp_study/webqsp_census.py` | `hetionet_census.json`, `census.json`, `webqsp_census.json` |
| Table 1, confidence intervals | `bootstrap_pass.py` | `bootstrap_ci.json` |
| Table 2, the drug query | `primekg_study/drug_slice.py` | `drug_slice.json` |
| Table 3, four retrieval arms | `classifier_study/retrieve.py` | `retrieval.json` |
| Table 4, four splitting protocols | `classifier_study/classify.py` | `classifier.json` |
| Table 5, predicted against measured eviction | `budget.py` | `budget.json`, key `validation_hetionet` |
| Table 6, the context budget | `budget.py` | `budget.json`, key `graphs` |
| Table 7, three ways to retrieve on WebQSP | `budget.py`, `webqsp_study/webqsp_classify.py` | `budget.json`, `webqsp_classifier.json` |
| Section 5.1, sensitivity to the type restriction | `sensitivity.py` | `sensitivity.json` |
| Section 5.3, leave-one-family-out | `classifier_study/lofo.py` | `classifier_lofo.json` |
| Fig. 2, 3, 4, 5, 6 | `figures/make_figs2.py` | `figures/fig8`, `fig6`, `fig9`, `fig7`, `fig10` |

Figure 1 is a schematic of an ambiguous entity beside a control entity. It illustrates
Proposition 1 and encodes no measurement, so its drawing script is kept with the
manuscript source rather than here.

## Layout

```
reproduce.py          entry point: --check, --all, --stage, --list
kgcensus.py           the standalone census tool
budget.py             closed-form eviction model and the context budget
bootstrap_pass.py     entity-clustered bootstrap intervals
sensitivity.py        sensitivity to the queryable-entity-type restriction
hetionet_study/       Hetionet census, both degree models
primekg_study/        PrimeKG census, the drug slice, cross-graph comparison
classifier_study/     query construction, relation classifier, four retrieval arms
webqsp_study/         WebQSP census and classifier on real questions
figures/              the figures in the paper and the script that draws them
```

Result JSON sits next to the script that wrote it. `reproduce.py` resolves each file by
name across those directories, so `--check` works on a fresh checkout and equally after a
rerun writes new output into a `census/` directory beside its script.

## Citation

See `CITATION.cff`, or cite the archived release at [ARCHIVE DOI TO BE INSERTED].

## Licence

MIT, see `LICENSE`. This covers the code and the result files in this repository. The
knowledge graphs are not included and are governed by their own licences at the sources
listed above.
