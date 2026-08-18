"""Question templates for the 24 Hetionet relation types.

Templates are grouped into named *paraphrase families*, each a distinct way of
asking for the same relation.  The evaluation holds whole families out, so a
classifier is tested on phrasings it has never seen rather than on new entities
slotted into phrasings it has memorised.  Reporting accuracy on a random split of
instantiated questions instead would mostly measure template identification, which
is why both numbers are reported and compared.

Families, in rough order of distance from the training phrasings:

  direct     the plain question form
  formal     clinical or technical register
  casual     how a non-specialist would ask
  imperative a retrieval instruction rather than a question
  indirect   the relation implied by a scenario, never named

`indirect` and `imperative` are the held-out families by default.  `indirect` in
particular never uses the relation's own vocabulary, so it is the hardest case and
the one closest to how a real user question arrives.

Each template contains a single {e} placeholder for the seed entity name.
"""

FAMILIES = ["direct", "formal", "casual", "imperative", "indirect"]
HELD_OUT_DEFAULT = ["imperative", "indirect"]

TEMPLATES = {
    # ---------------------------------------------------------------- Anatomy
    "AdG": {
        "direct": ["Which genes are downregulated in {e}?"],
        "formal": ["Which genes show decreased expression in {e} tissue?"],
        "casual": ["What genes are turned down in {e}?"],
        "imperative": ["List the genes with reduced expression in {e}."],
        "indirect": ["A transcriptomic panel of {e} shows several genes below "
                     "baseline. Which genes are these?"],
    },
    "AeG": {
        "direct": ["Which genes are expressed in {e}?"],
        "formal": ["Which genes show expression in {e} tissue?"],
        "casual": ["What genes are active in {e}?"],
        "imperative": ["List the genes expressed in {e}."],
        "indirect": ["A researcher is profiling {e} and wants to know which genes "
                     "are present in this tissue. Which are they?"],
    },
    "AuG": {
        "direct": ["Which genes are upregulated in {e}?"],
        "formal": ["Which genes show increased expression in {e} tissue?"],
        "casual": ["What genes are ramped up in {e}?"],
        "imperative": ["List the genes with elevated expression in {e}."],
        "indirect": ["A transcriptomic panel of {e} shows several genes above "
                     "baseline. Which genes are these?"],
    },
    # --------------------------------------------------------------- Compound
    "CbG": {
        "direct": ["Which genes does {e} bind?"],
        "formal": ["What are the molecular binding targets of {e}?"],
        "casual": ["What does {e} attach to in the body?"],
        "imperative": ["List the binding targets of {e}."],
        "indirect": ["A pharmacologist wants the protein products {e} physically "
                     "docks with. What are they?"],
    },
    "CcSE": {
        "direct": ["What side effects does {e} cause?"],
        "formal": ["What adverse reactions are associated with administration of {e}?"],
        "casual": ["What are the bad reactions people get from {e}?"],
        "imperative": ["List the adverse events reported for {e}."],
        "indirect": ["A patient started {e} last week and is feeling unwell. What "
                     "unwanted reactions are known for this drug?"],
    },
    "CdG": {
        "direct": ["Which genes does {e} downregulate?"],
        "formal": ["Which genes show decreased expression following {e} exposure?"],
        "casual": ["What genes does {e} turn down?"],
        "imperative": ["List the genes suppressed by {e}."],
        "indirect": ["After treatment with {e}, a set of transcripts drops below "
                     "baseline. Which genes are these?"],
    },
    "CpD": {
        "direct": ["Which diseases does {e} palliate?"],
        "formal": ["For which conditions does {e} provide symptomatic relief without "
                   "modifying the disease?"],
        "casual": ["What conditions does {e} help ease the symptoms of?"],
        "imperative": ["List the conditions whose symptoms {e} relieves."],
        "indirect": ["A patient is given {e} for comfort rather than cure. What "
                     "condition is being managed?"],
    },
    "CrC": {
        "direct": ["Which compounds resemble {e}?"],
        "formal": ["Which compounds are structurally similar to {e}?"],
        "casual": ["What drugs are a lot like {e}?"],
        "imperative": ["List compounds chemically similar to {e}."],
        "indirect": ["A formulary needs a chemically comparable substitute for {e}. "
                     "What are the candidates?"],
    },
    "CtD": {
        "direct": ["Which diseases does {e} treat?"],
        "formal": ["For which conditions is {e} therapeutically indicated?"],
        "casual": ["What is {e} used for?"],
        "imperative": ["List the diseases treated by {e}."],
        "indirect": ["A patient has been prescribed {e}. What condition is it "
                     "intended to treat?"],
    },
    "CuG": {
        "direct": ["Which genes does {e} upregulate?"],
        "formal": ["Which genes show increased expression following {e} exposure?"],
        "casual": ["What genes does {e} ramp up?"],
        "imperative": ["List the genes induced by {e}."],
        "indirect": ["After treatment with {e}, a set of transcripts rises above "
                     "baseline. Which genes are these?"],
    },
    # ---------------------------------------------------------------- Disease
    "DaG": {
        "direct": ["Which genes are associated with {e}?"],
        "formal": ["Which genes have a reported association with {e}?"],
        "casual": ["What genes are linked to {e}?"],
        "imperative": ["List the genes associated with {e}."],
        "indirect": ["A genetics review of {e} lists the genes implicated in it. "
                     "Which genes appear?"],
    },
    "DdG": {
        "direct": ["Which genes are downregulated in {e}?"],
        "formal": ["Which genes show decreased expression in patients with {e}?"],
        "casual": ["What genes are turned down in people with {e}?"],
        "imperative": ["List the genes underexpressed in {e}."],
        "indirect": ["Comparing patients with {e} against controls, some transcripts "
                     "are lower in the patient group. Which genes are these?"],
    },
    "DlA": {
        "direct": ["Where in the body does {e} localize?"],
        "formal": ["Which anatomical structures are affected by {e}?"],
        "casual": ["What body parts does {e} show up in?"],
        "imperative": ["List the anatomical sites involved in {e}."],
        "indirect": ["A clinician needs to know which organs to examine in a patient "
                     "with {e}. Which sites are involved?"],
    },
    "DpS": {
        "direct": ["What symptoms does {e} present?"],
        "formal": ["What is the clinical presentation of {e}?"],
        "casual": ["What does {e} feel like, symptom wise?"],
        "imperative": ["List the symptoms of {e}."],
        "indirect": ["A patient is later confirmed to have {e}. What complaints would "
                     "they most likely have reported?"],
    },
    "DrD": {
        "direct": ["Which diseases resemble {e}?"],
        "formal": ["Which conditions are nosologically similar to {e}?"],
        "casual": ["What other conditions are a lot like {e}?"],
        "imperative": ["List the diseases similar to {e}."],
        "indirect": ["A differential diagnosis is being drawn up for a case that may "
                     "be {e}. What related conditions belong on it?"],
    },
    "DuG": {
        "direct": ["Which genes are upregulated in {e}?"],
        "formal": ["Which genes show increased expression in patients with {e}?"],
        "casual": ["What genes are ramped up in people with {e}?"],
        "imperative": ["List the genes overexpressed in {e}."],
        "indirect": ["Comparing patients with {e} against controls, some transcripts "
                     "are higher in the patient group. Which genes are these?"],
    },
    # ------------------------------------------------------------------- Gene
    "GcG": {
        "direct": ["Which genes covary with {e}?"],
        "formal": ["Which genes show correlated expression with {e} across tissues?"],
        "casual": ["What genes go up and down together with {e}?"],
        "imperative": ["List the genes whose expression tracks {e}."],
        "indirect": ["Across many samples, some genes move in step with {e} without "
                     "any known physical contact. Which genes are these?"],
    },
    "GiG": {
        "direct": ["Which genes does {e} interact with?"],
        "formal": ["Which gene products form physical interactions with {e}?"],
        "casual": ["What genes does {e} work together with?"],
        "imperative": ["List the interaction partners of {e}."],
        "indirect": ["A pulldown assay on the product of {e} recovers several other "
                     "proteins. Which genes encode them?"],
    },
    "GpBP": {
        "direct": ["Which biological processes does {e} participate in?"],
        "formal": ["In which biological processes is {e} annotated to participate?"],
        "casual": ["What body processes is {e} part of?"],
        "imperative": ["List the biological processes involving {e}."],
        "indirect": ["An annotation report for {e} names the broader physiological "
                     "activities it takes part in. What are they?"],
    },
    "GpCC": {
        "direct": ["Which cellular components does {e} participate in?"],
        "formal": ["In which cellular components is the product of {e} localized?"],
        "casual": ["Where inside the cell does {e} operate?"],
        "imperative": ["List the cellular components associated with {e}."],
        "indirect": ["Imaging shows where the product of {e} sits within the cell. "
                     "Which structures are these?"],
    },
    "GpMF": {
        "direct": ["Which molecular functions does {e} participate in?"],
        "formal": ["Which molecular functions are attributed to the product of {e}?"],
        "casual": ["What does the {e} protein actually do at the molecular level?"],
        "imperative": ["List the molecular functions of {e}."],
        "indirect": ["A biochemical assay characterises what the product of {e} does "
                     "to its substrate. What activities are found?"],
    },
    "GpPW": {
        "direct": ["Which pathways does {e} participate in?"],
        "formal": ["In which signalling or metabolic pathways is {e} annotated?"],
        "casual": ["What pathways is {e} part of?"],
        "imperative": ["List the pathways involving {e}."],
        "indirect": ["A pathway enrichment analysis returns the routes that {e} "
                     "belongs to. Which are they?"],
    },
    "Gr>G": {
        "direct": ["Which genes does {e} regulate?"],
        "formal": ["Which genes are under transcriptional control of {e}?"],
        "casual": ["What genes does {e} control?"],
        "imperative": ["List the regulatory targets of {e}."],
        "indirect": ["Knocking out {e} changes the transcription of several downstream "
                     "genes. Which genes are these?"],
    },
    # ---------------------------------------------------- Pharmacologic Class
    "PCiC": {
        "direct": ["Which compounds are included in {e}?"],
        "formal": ["Which compounds are classified under {e}?"],
        "casual": ["What drugs count as {e}?"],
        "imperative": ["List the compounds in the {e} class."],
        "indirect": ["A formulary section headed {e} lists its member drugs. Which "
                     "compounds appear?"],
    },
}

# Full names, used for the LLM classifier prompt and for reporting.
RELATION_NAMES = {
    "AdG": "Anatomy downregulates Gene",
    "AeG": "Anatomy expresses Gene",
    "AuG": "Anatomy upregulates Gene",
    "CbG": "Compound binds Gene",
    "CcSE": "Compound causes Side Effect",
    "CdG": "Compound downregulates Gene",
    "CpD": "Compound palliates Disease",
    "CrC": "Compound resembles Compound",
    "CtD": "Compound treats Disease",
    "CuG": "Compound upregulates Gene",
    "DaG": "Disease associates Gene",
    "DdG": "Disease downregulates Gene",
    "DlA": "Disease localizes Anatomy",
    "DpS": "Disease presents Symptom",
    "DrD": "Disease resembles Disease",
    "DuG": "Disease upregulates Gene",
    "GcG": "Gene covaries Gene",
    "GiG": "Gene interacts Gene",
    "GpBP": "Gene participates in Biological Process",
    "GpCC": "Gene participates in Cellular Component",
    "GpMF": "Gene participates in Molecular Function",
    "GpPW": "Gene participates in Pathway",
    "Gr>G": "Gene regulates Gene",
    "PCiC": "Pharmacologic Class includes Compound",
}

# Relation pairs that differ only by the direction or degree of an effect.  These
# are the cases entity-constrained selection cannot help with, since both members
# of each pair are available on the same seed entity.
CONFUSABLE_GROUPS = [
    ("AdG", "AuG", "AeG"),
    ("CdG", "CuG"),
    ("DdG", "DuG", "DaG"),
    ("CtD", "CpD"),
    ("GpBP", "GpCC", "GpMF", "GpPW"),
    ("GcG", "GiG", "Gr>G"),
]


def sanity_check():
    missing = []
    for abbrev, fams in TEMPLATES.items():
        for f in FAMILIES:
            if f not in fams or not fams[f]:
                missing.append((abbrev, f))
        for f, tpls in fams.items():
            for t in tpls:
                if "{e}" not in t:
                    missing.append((abbrev, f, "no placeholder"))
    assert set(TEMPLATES) == set(RELATION_NAMES), (
        set(TEMPLATES) ^ set(RELATION_NAMES))
    return missing


if __name__ == "__main__":
    m = sanity_check()
    n = sum(len(v) for fams in TEMPLATES.values() for v in fams.values())
    print("relations: %d, families: %d, templates: %d" % (len(TEMPLATES), len(FAMILIES), n))
    print("problems:", m if m else "none")
