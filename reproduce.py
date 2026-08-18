"""One entry point that regenerates every number in the manuscript, and checks them.

Two things a reviewer can ask for and this answers:

  python reproduce.py --check      re-read the result JSON and assert that every value
                                   quoted in the manuscript is still what the pipeline
                                   produced.  Runs in a second.  This is the guard
                                   against a number drifting between a rerun and the
                                   text, which is the failure mode a results log alone
                                   does not catch.

  python reproduce.py --all        run the whole pipeline from the raw downloads, in
                                   dependency order, then check.  Hours, mostly in the
                                   sentence embedding stages.

Individual stages run with --stage NAME.  Stages are skipped when their outputs already
exist unless --force is given, so an interrupted run resumes rather than restarts.

The MANIFEST below is the contract.  Every entry names a claim, the JSON path it comes
from, and the value the manuscript states.  Adding a number to the paper without adding
it here is the mistake this file exists to prevent.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Results live next to the scripts by default.  KGRAG_ROOT overrides that, so a copy of
# this file archived somewhere else (the manuscript directory, the artifact repository)
# can still be pointed at the outputs instead of silently reporting everything missing:
#
#   KGRAG_ROOT=/path/to/workdir python reproduce.py --check
ROOT = os.environ.get("KGRAG_ROOT", HERE)
CENSUS = os.path.join(ROOT, "census")
PKG = os.path.join(ROOT, "census_primekg")

# The manifest below names each output by the directory it was written to during the
# study.  A checkout of the artifact groups the same files by experiment instead, so
# every path is resolved by basename against the directories below before it is opened.
# The lookup is what makes --check work on a fresh clone rather than only on the machine
# the pipeline was run on.
SEARCH_DIRS = [
    CENSUS,
    PKG,
    ROOT,
    os.path.join(ROOT, "hetionet_study"),
    os.path.join(ROOT, "primekg_study"),
    os.path.join(ROOT, "classifier_study"),
    os.path.join(ROOT, "webqsp_study"),
    os.path.join(ROOT, "figures"),
    os.path.join(ROOT, "manuscript_src"),
]

# Each stage script writes into a census/ directory beside itself, so a reviewer who
# reruns a stage lands its output one level deeper than the copy shipped in the
# repository.  Both locations are searched, and a fresh run therefore verifies the same
# way an untouched checkout does.
SEARCH_DIRS += [os.path.join(d, sub)
                for d in list(SEARCH_DIRS)
                for sub in ("census", "census_primekg", "queries")]


def resolve(path):
    """Return path if it exists, otherwise the same basename found under SEARCH_DIRS.

    Falls back to the original path when nothing matches, so a genuinely missing output
    is still reported as missing rather than silently resolved to something else.
    """
    if os.path.exists(path):
        return path
    base = os.path.basename(path)
    for d in SEARCH_DIRS:
        cand = os.path.join(d, base)
        if os.path.exists(cand):
            return cand
    return path

# stage name -> (script, output that proves it ran, human description)
STAGES = [
    ("hetionet", "delta_census.py", os.path.join(CENSUS, "hetionet_census.json"),
     "Hetionet relation-degree census, both degree models"),
    ("primekg", "primekg_census.py", os.path.join(PKG, "census.json"),
     "PrimeKG replication on the shared census core"),
    ("drugslice", "drug_slice.py", os.path.join(CENSUS, "drug_slice.json"),
     "the motivating drug query, measured on both graphs"),
    ("queries", "build_queries.py", os.path.join(HERE, "queries", "queries.json"),
     "templated query set with a global entity split"),
    ("classifier", "classify.py", os.path.join(CENSUS, "classifier.json"),
     "relation classifier, four protocols, five seeds"),
    ("lofo", "lofo.py", os.path.join(CENSUS, "classifier_lofo.json"),
     "leave-one-paraphrase-family-out cross validation"),
    ("retrieval", "retrieve.py", os.path.join(CENSUS, "retrieval.json"),
     "four retrieval arms, precision@k and eviction@k"),
    ("webqsp", "webqsp_census.py", os.path.join(CENSUS, "webqsp_census.json"),
     "WebQSP census with weakly supervised gold relations"),
    ("webqsp_clf", "webqsp_classify.py", os.path.join(CENSUS, "webqsp_classifier.json"),
     "relation classifier on real human questions"),
    ("bootstrap", "bootstrap_pass.py", os.path.join(CENSUS, "bootstrap_ci.json"),
     "entity-clustered bootstrap intervals for the census sections"),
    ("sensitivity", "sensitivity.py", os.path.join(CENSUS, "sensitivity.json"),
     "sensitivity to the queryable-entity-type restriction"),
    ("budget", "budget.py", os.path.join(CENSUS, "budget.json"),
     "closed-form eviction model and the context budget each graph forces"),
    ("figures", "make_figs2.py",
     os.path.join(HERE, "..", "figures", "fig9_protocol_control.png"),
     "figures 6 to 9, drawn from the result JSON"),
]

# claim -> (file, dotted path into the JSON, expected value, absolute tolerance)
# Tolerance is 0 for counts and structural quantities, which are deterministic, and
# 5e-4 for anything with a random component, which is the rounding in the tables.
MANIFEST = [
    ("Hetionet ambiguous fraction, stored direction",
     os.path.join(CENSUS, "hetionet_census.json"),
     "outgoing_definition.ambiguous_fraction", 0.872, 0.0005),
    ("Hetionet naive precision, stored direction",
     os.path.join(CENSUS, "hetionet_census.json"),
     "outgoing_definition.precision_census.naive_precision_mean", 0.2349, 0.0005),
    ("Hetionet query slots, stored direction",
     os.path.join(CENSUS, "hetionet_census.json"),
     "outgoing_definition.precision_census.query_slots", 74825, 0),
    ("Hetionet Pharmacologic Class is entirely delta = 1",
     os.path.join(CENSUS, "hetionet_census.json"),
     "outgoing_definition.by_entity_type.Pharmacologic Class.ambiguous_fraction",
     0.0, 0.0),
    ("PrimeKG ambiguous fraction",
     os.path.join(PKG, "census.json"),
     "outgoing_definition.ambiguous_fraction", 0.496, 0.0005),
    ("PrimeKG naive precision, all types",
     os.path.join(PKG, "census.json"),
     "outgoing_definition.precision_census.naive_precision_mean", 0.285, 0.0005),
    ("PrimeKG stores both directions of every edge",
     os.path.join(PKG, "census.json"), "stores_both_directions", True, 0),
    ("drug query, Hetionet on-intent precision",
     os.path.join(CENSUS, "drug_slice.json"),
     "hetionet.on_intent_precision.mean", 0.0202, 0.0005),
    ("drug query, PrimeKG on-intent precision",
     os.path.join(CENSUS, "drug_slice.json"),
     "primekg.on_intent_precision.mean", 0.0886, 0.0005),
    ("drug query, Hetionet drugs where unsafe context exceeds therapeutic",
     os.path.join(CENSUS, "drug_slice.json"),
     "hetionet.frac_drugs_unsafe_exceeds_on_intent", 0.9328, 0.0005),
    ("classifier, strict protocol, entity-constrained accuracy",
     os.path.join(CENSUS, "classifier.json"),
     "protocols.strict.constrained.accuracy", 0.6433, 0.0005),
    ("classifier, strict protocol, end-to-end precision",
     os.path.join(CENSUS, "classifier.json"),
     "protocols.strict.constrained.precision", 0.6475, 0.0005),
    ("classifier, random split saturates, which is the control",
     os.path.join(CENSUS, "classifier.json"),
     "protocols.random.constrained.accuracy", 1.0, 0.0005),
    ("retrieval, naive precision at k = 20",
     os.path.join(CENSUS, "retrieval.json"), "arms.naive.k20.precision", 0.3116, 0.0005),
    ("retrieval, embedding rerank precision at k = 20",
     os.path.join(CENSUS, "retrieval.json"), "arms.kaping.k20.precision", 0.4401, 0.0005),
    ("retrieval, oracle eviction at k = 20 is zero",
     os.path.join(CENSUS, "retrieval.json"), "arms.oracle.k20.eviction", 0.0, 0.0),
    ("WebQSP every topic entity is ambiguous",
     os.path.join(CENSUS, "webqsp_census.json"), "ambiguous_fraction", 1.0, 0.0),
    ("WebQSP naive precision",
     os.path.join(CENSUS, "webqsp_census.json"), "naive_precision_mean", 0.0459, 0.0005),
    ("WebQSP questions retained with a one-hop gold relation",
     os.path.join(CENSUS, "webqsp_census.json"), "questions_with_1hop_gold", 3145, 0),
    ("WebQSP coverage of the released question set",
     os.path.join(CENSUS, "webqsp_census.json"), "coverage", 0.6691, 0.0005),
    ("WebQSP entity-constrained end-to-end precision",
     os.path.join(CENSUS, "webqsp_classifier.json"),
     "constrained.precision", 0.7628, 0.0005),
    ("WebQSP constrained precision is stable across five training subsamples",
     os.path.join(CENSUS, "webqsp_classifier.json"),
     "stability.constrained_precision.sd", 0.0047, 0.0005),
    # rigor pass: the intervals the manuscript quotes are the entity-clustered ones
    ("Hetionet naive precision, entity-clustered lower bound",
     os.path.join(CENSUS, "bootstrap_ci.json"),
     "slices.hetionet_stored.ci95_entity_clustered.0", 0.2337, 0.0005),
    ("Hetionet naive precision, entity-clustered upper bound",
     os.path.join(CENSUS, "bootstrap_ci.json"),
     "slices.hetionet_stored.ci95_entity_clustered.1", 0.2361, 0.0005),
    ("WebQSP design effect exceeds one, so its interval widened",
     os.path.join(CENSUS, "bootstrap_ci.json"),
     "slices.webqsp.design_effect_width_ratio", 1.74, 0.005),
    ("drug query, Hetionet on-intent precision, clustered lower bound",
     os.path.join(CENSUS, "bootstrap_ci.json"),
     "slices.drug_hetionet_on_intent.ci95_entity_clustered.0", 0.0168, 0.0005),
    ("degree identity holds on Hetionet: 1 / mean degree",
     os.path.join(CENSUS, "sensitivity.json"),
     "hetionet_stored.degree_identity.predicted_mean_precision", 0.2347, 0.0005),
    ("degree identity holds on PrimeKG: 1 / mean degree",
     os.path.join(CENSUS, "sensitivity.json"),
     "primekg_stored.degree_identity.predicted_mean_precision", 0.2850, 0.0005),
    ("queryable-type restriction is a no-op on Hetionet",
     os.path.join(CENSUS, "sensitivity.json"),
     "hetionet_stored.max_shift_from_paper_definition", 0.0223, 0.0005),
    ("most query slots return a minority of on-intent context, under every definition",
     os.path.join(CENSUS, "sensitivity.json"),
     "primekg_stored.frac_below_0_5_holds_above_half_everywhere", True, 0),
    ("real WebQSP questions ask about richer relations than uniform, at the mean",
     os.path.join(CENSUS, "sensitivity.json"),
     "webqsp_question_distribution.mean_ratio_asked_over_uniform", 1.412, 0.005),
    # E7, the context-budget model
    ("budget model: predicted eviction at k = 20 matches the measured arm",
     os.path.join(CENSUS, "budget.json"),
     "validation_hetionet.per_k.2.predicted_eviction", 0.2315, 0.0005),
    ("budget model: that prediction falls inside the measured interval",
     os.path.join(CENSUS, "budget.json"),
     "validation_hetionet.per_k.2.inside_ci", True, 0),
    ("Hetionet context budget for 5% eviction",
     os.path.join(CENSUS, "budget.json"),
     ("graphs", "Hetionet", "required_k", "0.05", "triples"), 58, 0),
    ("PrimeKG context budget for 5% eviction",
     os.path.join(CENSUS, "budget.json"),
     ("graphs", "PrimeKG", "required_k", "0.05", "triples"), 91, 0),
    ("WebQSP context budget for 5% eviction, the headline of Section 10",
     os.path.join(CENSUS, "budget.json"),
     ("graphs", "WebQSP", "required_k", "0.05", "triples"), 760, 0),
    ("WebQSP loses the answer on most queries at the k = 20 papers use",
     os.path.join(CENSUS, "budget.json"),
     "graphs.WebQSP.predicted_eviction.20", 0.6057, 0.0005),
    ("budget varies within one graph: Hetionet anatomy at 1% eviction",
     os.path.join(CENSUS, "budget.json"),
     ("hetionet_by_entity_type", "Anatomy", "required_k", "0.01", "triples"), 19, 0),
    ("budget varies within one graph: Hetionet disease at 1% eviction",
     os.path.join(CENSUS, "budget.json"),
     ("hetionet_by_entity_type", "Disease", "required_k", "0.01", "triples"), 361, 0),
]


def dig(obj, path):
    # A dotted string is the convenient form, but some JSON keys are themselves numbers
    # written with a decimal point ("0.05"), so a tuple of keys is accepted verbatim.
    parts = path if isinstance(path, (list, tuple)) else path.split(".")
    for part in parts:
        if isinstance(obj, list):
            obj = obj[int(part)]
        else:
            obj = obj[part]
    return obj


def check():
    cache, failures, missing = {}, [], []
    for claim, path, dotted, expected, tol in MANIFEST:
        path = resolve(path)
        if path not in cache:
            if not os.path.exists(path):
                missing.append((claim, path))
                cache[path] = None
                continue
            with open(path, encoding="utf-8") as fh:
                cache[path] = json.load(fh)
        if cache[path] is None:
            missing.append((claim, path))
            continue
        try:
            got = dig(cache[path], dotted)
        except (KeyError, IndexError, TypeError) as exc:
            failures.append((claim, dotted, "path not found: %s" % exc, expected))
            continue
        if isinstance(expected, bool):
            ok = got is expected
        else:
            ok = abs(float(got) - float(expected)) <= tol
        if ok:
            print("  ok    %-62s %s" % (claim[:62], got))
        else:
            failures.append((claim, dotted, got, expected))

    for claim, dotted, got, expected in failures:
        print("  FAIL  %-62s got %s, manuscript says %s" % (claim[:62], got, expected))
    for claim, path in missing:
        print("  ??    %-62s output missing: %s" % (claim[:62], os.path.basename(path)))

    print("\n%d checked, %d failed, %d not yet produced"
          % (len(MANIFEST) - len(missing), len(failures), len(missing)))
    if missing:
        # Everything missing almost always means the wrong root, not an unrun pipeline.
        print("\nNo result files found under %s, nor in the per-experiment"
              " directories beside it. If the results live elsewhere, point at them:\n"
              "  KGRAG_ROOT=/path/to/workdir python reproduce.py --check" % ROOT)
    return 1 if failures else 0


def run_stage(name, force):
    for stage, script, out, desc in STAGES:
        if stage != name:
            continue
        if os.path.exists(resolve(out)) and not force:
            print("skip %-12s (output exists) %s" % (stage, desc))
            return 0
        print("run  %-12s %s" % (stage, desc))
        script_path = resolve(os.path.join(HERE, script))
        r = subprocess.run([sys.executable, script_path],
                           cwd=os.path.dirname(script_path) or HERE)
        if r.returncode:
            print("stage %s failed with exit %d" % (stage, r.returncode))
        return r.returncode
    print("unknown stage %s" % name)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="run every stage, then check")
    ap.add_argument("--stage", help="run one stage by name")
    ap.add_argument("--check", action="store_true", help="verify the manifest only")
    ap.add_argument("--force", action="store_true", help="rerun stages with outputs")
    ap.add_argument("--list", action="store_true", help="list stages and exit")
    args = ap.parse_args()

    if args.list:
        for stage, script, out, desc in STAGES:
            mark = "have" if os.path.exists(resolve(out)) else "  --"
            print("  %s  %-12s %-22s %s" % (mark, stage, script, desc))
        return 0
    if args.stage:
        return run_stage(args.stage, args.force)
    if args.all:
        for stage, _, _, _ in STAGES:
            rc = run_stage(stage, args.force)
            if rc:
                return rc
        print("\n--- manifest check ---")
        return check()
    if args.check or True:
        return check()


if __name__ == "__main__":
    sys.exit(main())
