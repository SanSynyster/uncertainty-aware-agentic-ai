# UA-005A-R — Canonical evidence formatting sensitivity

This versioned sensitivity reused all 138 original five-passage responses and acquired one new eight-passage response for every question. The model, Prompt A, question, evidence identities, ranking order, and generation settings were held to the frozen UA-005A values. The appended evidence used the canonical single-prefix formatter. The newly generated ledger is separate from the historical raw ledger.

## Results

| Outcome | Historical five | Historical eight, duplicated prefix | Corrected eight |
|---|---:|---:|---:|
| Assignments | 138 | 138 | 138 |
| Accepted answers | 106 | 123 | 121 |
| All-assignment exact match | 0.1594 | 0.1957 | 0.1594 |
| All-assignment token F1 | 0.2881 | 0.3557 | 0.3049 |

The historical five-to-eight F1 difference was +0.0676. With corrected formatting, the five-to-eight difference was +0.0168. Exact match had four incorrect-to-correct and four correct-to-incorrect transitions under corrected formatting, for zero net change. Among the 104 investigations accepted in both corrected conditions, mean token F1 decreased by .0104. The overall positive F1 difference therefore reflects which cases received an accepted answer as well as answer quality conditional on both answers being accepted; this conditional comparison is not a causal decomposition. The earlier exact-match gain does not remain.

By initial annotated-support status, corrected eight versus five passages changed F1 by +.0593 among the 81 initially incomplete cases and −.0437 among the 57 initially complete cases. By question type, the differences were +.0361 for 77 bridge questions and −.0076 for 61 comparison questions. These are descriptive subgroup comparisons from one new generation and do not establish semantic answer improvement.

Corrected eight-passage answers had 121 structurally valid candidates, and all 121 were operationally accepted. Valid visible citations were present in 137/138 responses. Structural validity, operational acceptance and citation validity are separate observations; none establishes semantic correctness or entailment. The regenerated whole-token containment diagnostic is 65/138 (47.1%); it is lexical, not semantic.

Comparing the two eight-passage runs, corrected-format F1 was 0.0508 lower, exact match was five cases lower, and accepted coverage was two cases lower. Since this was a separate model execution, the difference cannot be attributed solely to formatting; generation variability and formatting both remain possible contributors.

The corrected saved-answer policy composition retained a positive point estimate for structured allocation: versus random, +0.0224 all-assignment exact-match accuracy (group-bootstrap 95% interval [0.0054, 0.0432]); versus retrieval-only uncertainty, +0.0296 [0.0000, 0.0652]. These are exploratory fixed-policy estimates from 138 development cases with 2,000 connected-group resamples, not an independent confirmation.

## Cost and provenance

The 138 corrected eight-passage calls reported 103,055 prompt tokens, 17,762 completion tokens, 120,817 total tokens, and 1,329.0 seconds summed provider latency. Historical five- and eight-passage requests and results remain preserved. The corrected acquisition used the same pinned Qwen3 4B digest and Ollama 0.40.11.

Scoring is offline and versioned. `evaluations/local_llm_runs/ua005a/format-sensitivity-v1/` contains local raw and derived artifacts and is not committed. Reproduce derived scores with:

```bash
uv run python scripts/run_ua005a_formatting_sensitivity.py --score-only --overwrite-scores
```

No precise numerical go/no-go rule was frozen for this sensitivity. It proceeded because the duplicated source prefix affected every appended passage and warranted a bounded correction check. This was a new generation; formatting effects cannot be separated from ordinary run-to-run variability. The experiment does not replace UA-005A and the combined independent confirmation used the corrected formatter.
