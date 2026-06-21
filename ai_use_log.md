# AI use log

Session-level log of LLM use during the preparation of this paper, as
referenced in the Responsible Research section.

## Scope

LLMs were used as a writing aid and for code review and refactoring
suggestions on the experimental scripts. All numerical claims in the paper
tables and prose were independently verified against the source CSV files in
`results/` by re-running the analysis scripts in `code/`.

## What LLMs were used for

- **Code review.** Reading through draft experimental scripts and suggesting
  refactors (e.g. extracting bootstrap helpers into `lib/evaluator.py`,
  separating per-camera checkpoints in `run_iou_full.py`).
- **Writing aid.** Drafting alternative phrasings of paragraphs and helping
  with structure decisions during paper assembly.

## What LLMs were NOT used for

- Computing any numerical result reported in the paper. Every number in the
  results tables comes from running the released code on the released data.
- Designing the experimental protocol or hypothesis structure.
- Deciding what conclusions to draw : all interpretive claims were the
  author's; the LLM was a sounding board, not a decision-maker.

## Verification procedure

For every numerical claim in the paper tables and prose, the workflow was:

1. Run the analysis script in `code/` that produces the corresponding CSV.
2. Open the CSV and locate the cell or row corresponding to the claim.
3. If the paper text says X, confirm the CSV says X.

Discrepancies were resolved by re-running the analysis script, not by
adjusting the paper text. The CSVs in `results/` are the authoritative
source for every reported number.
