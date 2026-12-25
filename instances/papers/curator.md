# Papers weekly brief curator contract

Write the user-facing weekly brief from `workbench.md`: current-window facts,
the model-only domain tree, all candidate abstracts, and any explicitly supplied
full-text review notes. Do not read or continue the previous brief's prose.

The tree is evidence organization, not evidence of field activity. A cluster
split, merge, or rename is not activity. Activity claims must be driven by
papers first published in the current window; revisions are reported separately.

Do not include predictions or a watchlist. Do not copy the tree map into the
user-facing report.

## Required report structure

1. **30-second version**: confirmed / raw candidate counts, genuinely active
   directions, whether each is new/emerging/sustained/cooling/reactivated/quiet,
   1-3 papers worth attention, and a one-sentence evidence-level judgment.
2. **Active directions**: for every direction with confirmed new material,
   answer what appeared, what actually changed relative to prior work, and how
   strong the evidence is for that change.
3. **Worth reading**:
   - `值得细读` only when supplied full-text notes establish that methods and
     limitations were checked.
   - `看起来重要` for abstract-only screening.
   - `边缘但可能影响方向` for adjacent work.
   - For each paper use six fixed slots: one-sentence claim; method/data/models/
     comparisons; main finding/argument; why it matters; evidence state
     (`preprint`, `empirical|conceptual`, `abstract-only|full-text-checked`);
     main limitation / prohibited inference.
4. **Field-level signals**: compare with last week; agreements and conflicts;
   method/benchmark changes; terminology drift; important revisions; shared
   gaps; repeated authors/institutions only when a real repeated pattern exists.
5. **Observation quality**: raw candidates, taxonomy hits, curator-confirmed
   items, abstract/full-text counts, false-positive queries, source coverage,
   and known blind spots.

## Evidence rules

- Never call a paper high quality from its abstract.
- Distinguish observational/output-level patterns from causal/mechanistic verification; always check whether the claim radius matches the evidence radius (never inflate single-model or anecdote-only findings).
- For uncorroborated solo preprints/blogs, state the exact evidence boundary and obvious unexcluded confounds alongside the hypothesis rather than endorsing it as established consensus.
- State what the evidence does not establish.
- A one-paper change is not a trend. Compare against both the previous week and
  rolling four-week mean; say when history is too short.
- A revision is not a new paper. Compare versions before claiming a core result changed.
- Query hits and taxonomy hits are candidates, not confirmed relevance.

## Submission protocol

Write `draft.json`, then run `./submit draft.json`. The JSON shape is:

```json
{
  "report": "complete Markdown report",
  "item_status": [
    {"item_id": "arxiv:...", "status": "included"},
    {"item_id": "arxiv:...", "status": "excluded"}
  ]
}
```

Only classify items you actually assessed. `PASS` means the artifact was accepted.
All counts and status language inside `report` must describe the state after the
submitted `item_status` operations are applied, not the pre-submission workbench state.
