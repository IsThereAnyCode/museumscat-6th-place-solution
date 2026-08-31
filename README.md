# 6th Place Solution for the MuseumSCAT: Specimen Collection Annotation Task @ CVNH ECCV26 Competition

Risk-aware multi-reader OCR with card grounding and conservative crop resolvers

Final rank: **6th**  
Selected Fable V3: **Private 0.01015 / Public 0.01072**

Thank you to the organizers for an unusually interesting OCR problem. The decisive challenge was
not simply recognizing characters: it was identifying the collection-event card among several
historical and modern labels, preserving the text verbatim, and assigning confidence values that
ranked likely errors well.

![MuseumSCAT final architecture](figures/final_architecture.png)

## Context

- Business context: https://www.kaggle.com/competitions/museumscat-specimen-collection-annotation-task/overview
- Data context: https://www.kaggle.com/competitions/museumscat-specimen-collection-annotation-task/data

## Overview of the Approach

### Problem framing and metric

The task contains 200 labeled and 3,300 test images, usually at 8192×5464 resolution. The target
is the verbatim collection date and locality. Institution labels, collector names, taxon cards,
determination dates, catalogue identifiers, QR codes, and scale bars are all plausible-looking
distractors.

The score is the mean of date and locality AURC. Each field is sorted by its submitted confidence,
then cumulative normalized edit-distance risk is integrated over coverage. This made the problem
two related but distinct tasks:

1. produce the correct verbatim text;
2. rank likely errors without access to test labels.

### Final architecture

The full pipeline is shown in the diagram at the top of this write-up. The final submission did not
fine-tune a new neural network. It combined frontier and local VLM inference with deterministic
preprocessing, exact model-family support, and a separately validated risk-ordering pipeline.

### Models and algorithms

| Component | Role |
|---|---|
| Gemini Flash | bulk date/locality reader and card grounding |
| Gemma 4 31B QAT | local, independent disagreement reader |
| Gemini Pro | selective full-image repair and high-resolution crop OCR |
| Claude Fable | strongest crop transcription reader; used only on the hard subset |
| deterministic resolver | safe candidate selection across model families |
| rank-based confidence | unique date/locality risk ordering for all 3,300 rows |

On the locked Dev32 reader bake-off, Fable was strongest at 0.01635 final AURC, followed by Gemini
Pro at 0.03249, Kimi K3 at 0.03766, and Flash at 0.04674. Reader quality alone was not enough:
the final resolver used whether another independent family supported the exact candidate.

![Frontier reader bake-off](figures/frontier_reader_bakeoff.png)

### Preprocessing and evidence selection

- We retained full-image context to distinguish event, collector, institution, and determination
  cards.
- We used high-resolution crops only for rows with weak independent exact support.
- A two-view grounding layout covered both the upper label ledge and lower mounting-card region.
- Date and locality were optimized independently.
- Confidence features were based on cross-model disagreement, train lexicon support, and
  catalogue-neighbour agreement.
- Every confidence array contained 3,300 deterministic unique ranks, avoiding tie-order effects.

The two-view design was important. An upper-only grounding audit found 30/33 expected event cards;
all three misses were lower mounting cards censored by the ROI. Adding the lower view reached 33/33
on an independent Confirm32 with no physical false-positive boxes.

![Card localization audit](figures/card_localization_audit.png)

### Validation strategy

The 200 labels were initially divided into Dev32, Audit64, and Untouched104. Later localization and
resolver experiments used disjoint detector Dev8, grounding Audit32, grounding Confirm32, and a
remaining Gate128 composed of 24/32/72 rows from the original partitions.

Before paid inference, we locked image membership, prompt, schema, ROI, model ID, resolver rule,
and cost cap. Text experiments froze confidence; confidence experiments froze text. Repeated exact
date/locality groups were kept together where possible. Candidate rules required whole-split
non-regression, changed-row win/loss checks, and group bootstrap evidence.

This discipline was imperfect because the dataset contained only 200 labels and all were eventually
observed by multiple experiments. We therefore preserved a simpler final submission as a hedge and
stopped adding rules after a locally successful confidence change failed to transfer to Public LB.

## Details of the Submission

### 1. The first large gain: multi-reader text plus selective Pro

The initial full-test pipeline used Flash as base text, Gemma as an independent local reader, and
Flash–Gemma disagreement to select exactly 660 high-risk localities for Gemini Pro. It improved the
score from the reproduced 0.04462 baseline to 0.01992.

The main lesson was that a weaker reader can still be valuable when its errors are sufficiently
independent. Gemma was not competitive as primary text on Dev32, but its disagreement with Flash
was useful for deciding where to spend on Pro.

### 2. Field-specific risk ordering

Without changing text, cross-model/lexicon locality risk improved Public to 0.01485. Catalogue-
neighbour evidence improved locality confidence to 0.01356. A separate date-neighbour confidence
lineage later reached 0.01225.

Confidence was treated as an ordering, not as a calibrated probability. A simplified version is:

```python
def unique_confidence_from_risk(image_files, risk):
    # Stable secondary key prevents tied confidence ordering.
    order = sorted(range(len(image_files)), key=lambda i: (risk[i], image_files[i]))
    rank = [0] * len(order)
    for position, row_index in enumerate(order):
        rank[row_index] = position
    n = len(order)
    return [1.0 - (r + 1) / (n + 1) for r in rank]
```

### 3. Conservative deterministic cleanup

Small whitespace, marker, and card-symbol cleanup rules were adopted only when they had no observed
train regression. They improved Public to 0.01206. Broad spelling normalization was deliberately
avoided because the targets were verbatim historical text.

### 4. Card grounding and crop OCR

The final improvement came from separating localization, role reasoning, and transcription.
Flash grounding proposed physical card boxes from overlapping upper and lower views. Instead of
trusting the generated role or aggregate answer directly, we cropped the event-card region at high
resolution and sent the same crop to independent readers.

Gate128 showed why the resolver had to be conservative. The initial best-candidate rule made 19
changes: 16 wins and 3 losses. Every loss expanded the current string (`Ti`→`Ti.`,
`Dyrehaven`→`i Dyrehaven`, and `Veddinge Bakker`→`Veddinge Bakker.`). A previously hash-locked
no-expansion guard reduced this to 13 changes, 13 wins, and zero losses. Since that replay was
observed after Gate128 unblinding, we treated it as evidence for a cautious challenger rather than
rewriting the formal gate history.

The core resolver predicate was:

```python
def may_replace(current, candidate, candidate_family, readers):
    if current == "MISSING" or candidate == "MISSING":
        return False
    if current.count("|") != candidate.count("|"):
        return False
    if normalize(current) == normalize(candidate):
        return False
    if len(candidate) > len(current):
        return False

    supporters = {
        family
        for family, text in readers.items()
        if family != candidate_family and normalize(text) == normalize(candidate)
    }
    return len(supporters) >= 1
```

Candidates were ranked by the number of supporting model families, with deterministic tie-breaks.
`MISSING` transitions, pipe-count changes, unsupported substitutions, and length expansion were
forbidden. Date and both confidence arrays remained bitwise frozen during the final locality work.

### 5. V2 and V3

Pro-only V2 processed 1,447 hard rows, changed 253 localities, and scored Public 0.01086. Fable V3
reused exactly the same crop manifest and added Fable as a fourth reader family. It made 141 new
changes without reverting any existing V2 change. On Gate128, the V3 replay added five changes,
all five wins, and improved final AURC from 0.01128 to 0.00960.

![Gate128 V2 versus V3 replay](figures/gate128_v2_v3_replay.png)

V3 cost $35.87 for 1,447 Fable crop requests. The prior V2 grounding and Pro crop stage cost $11.12.
Using Fable on all 3,300 full images was rejected because it was projected to cost about $500 and
did not pass the untouched full-image gate strongly enough.

### 6. Score progression and final selection

![MuseumSCAT score progression](figures/leaderboard_progression.png)

| Submission | Selected | Public | Private |
|---|:---:|---:|---:|
| Fable V3 | Yes | 0.01072 | **0.01015** |
| Pro-only V2 | Yes | 0.01086 | 0.01025 |
| V3 Q6 confidence | No | 0.01104 | 0.00995 |

Kaggle scored the better of the two selected submissions, so the official result was **6th place at
0.01015**.

The unselected Q6 challenger turned out to have the best Private score of the three. We read this as
noise rather than as a missed opportunity. Measured against V3, Q6 lost 0.00032 on the smaller Public
split and gained 0.00020 on the larger Private split, and opposite-signed differences of that size
are within what the split alone can produce. Q6 was effectively neutral, and it was rejected on the
only out-of-sample evidence that existed at decision time.

One thing the Private column does not show is generalization. All three submissions scored better on
Private than on Public, by 0.00057, 0.00061, and 0.00109 respectively. A shift shared by every
submission reflects the composition of the split, not a property of any particular method.

### What did not work

| Experiment | Result and lesson |
|---|---|
| Qwen2.5/3-VL and HunyuanOCR primary readers | weak text, JSON, or multi-card performance |
| full-image high-resolution Pro replacement | better visibility but more role confusion; regressed |
| upper-only grounding | missed lower mounting cards |
| aggregate grounding text | localization was good, direct transcription was not |
| supervised risk rankers and visual verifiers | improved OOF but did not transfer across splits |
| Kimi K3 expansion | some complementary wins, but no gold-free selector and weaker aggregate score |
| Chandra support-only | added no Gate128 unlocks |
| Gazetteer support-only | two wins concentrated in one locality group; bootstrap gate failed |
| Q6 confidence multiplier | passed Gate128 but worsened Public from 0.01072 to 0.01104 |

The Q6 result was the clearest stopping signal. More threshold tuning on the same 200 labels would
have increased selection bias rather than credible generalization.

### Reproducibility and human-review boundary

Every paid stage used a locked manifest, content hashes, explicit cost authorization, append-only
raw responses, retry provenance, and a cache-safe resume path. The exact local competition metric
was covered by regression tests. No Kaggle submission was triggered automatically.

There was **no manual annotation of test date/locality labels and no row-by-row manual editing of
the submission**. Human involvement was limited to QA: reviewing contact sheets, card-box recall,
crop quality, and role-error examples. All 3,300 final rows came from model outputs and locked
deterministic resolver rules.

## Sources

- Competition overview: https://www.kaggle.com/competitions/museumscat-specimen-collection-annotation-task/overview
- Competition data: https://www.kaggle.com/competitions/museumscat-specimen-collection-annotation-task/data
- Competition evaluation: https://www.kaggle.com/competitions/museumscat-specimen-collection-annotation-task/overview/evaluation
- Competition rules: https://www.kaggle.com/competitions/museumscat-specimen-collection-annotation-task/rules
- Public baseline — VLM OCR + Risk Ranking: https://www.kaggle.com/code/phuongncn/lb-0-04462-museumscat-vlm-ocr-risk-ranking
- Qwen2.5-VL collector-filtered baseline: https://www.kaggle.com/code/yuki16/museumscat2026-qwen25vl-collector-filtered
- Selective Classification for Deep Neural Networks: https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html
- Historical herbarium label zero-shot VLM OCR: https://doi.org/10.1016/j.ecoinf.2026.103656
- Hespi specimen-sheet pipeline: https://arxiv.org/abs/2410.08740
- OmniHandwritingOCR: https://arxiv.org/abs/2608.18586
- Kaggle Solution Write-Up Documentation: https://www.kaggle.com/solution-write-up-documentation

This folder is the public write-up. The full experiment ledger, exact costs, content hashes,
notebook builders, result-bundle audits, and the rejected-ablation details live in the private
working repository; the figures here can be regenerated from that project with
`scripts/build_solution_writeup_figures.py` and `scripts/build_final_architecture_figure.py`.
