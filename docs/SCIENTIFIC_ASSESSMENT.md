# Scientific assessment

## Current executive assessment

The completed research programme does not establish a calibrated uncertainty-aware decision system, validated adaptive stopping/routing policy, or general multi-agent superiority. Structured requirement coverage helped discriminate annotated-support completeness in a specific 800-question confirmation, but that proxy is not answer correctness, semantic sufficiency or expected retrieval benefit. Model-based assessment was expensive, and resource-allocation results did not consistently improve answer quality or cost.

The principal positive end-to-end finding is UA-009B: on 400 HotpotQA bridge questions with pooled supplied contexts, simple entity-conditioned continuation improved all-assignment lexical token F1 over ordinary continuation by +.04818633 (grouped 95% interval [.026057, .071934]), using the same Qwen3 8B reader and matched passage budgets. Across the full 460-question population, it used about 3.1% more summed assignment elapsed time and nearly identical reported token totals. This result is bounded to one dataset family, one reader configuration and supplied-context retrieval; comparison questions did not show the same answer-quality improvement. UA-007D remains formally invalid as prospective confirmation after its post-freeze scoring defect; its corrected results are descriptive. UA-009C-B is an exploratory reused-population diagnostic and does not validate a stopping policy.

Implementation was developed in a Codex-assisted workflow. A separate AI-assisted review using Claude recomputed UA-009B endpoints from saved records; the experiment itself was not independently replicated. The owner oversaw the work and separately completed functional acceptance of the Investigation Studio; this is not external human peer review or experimental replication. Human semantic assessment remains pending, and blank packets are not completed ratings.

The final architecture retains initial-only retrieval, ordinary continuation as the baseline/fallback, and opt-in entity-conditioned continuation. Structured requirement coverage remains an optional diagnostic, disabled by default. No claim of semantic correctness, calibrated uncertainty, open-domain generalization, financial-crime effectiveness or validated adaptive decision-making is supported. Detailed evidence is in [Research results](research-results.md) and the [corrected UA-009B report](UA009B_EVALUATION_REPORT.md).

## Question and methodological path

The original question was whether dynamic, evidence-acquiring agent workflows improve supported investigation decisions and resource use over single-agent and fixed-workflow baselines. The protocol described paired strategies, identical evidence and budgets, and calibrated cost-sensitive decisions.

The implemented work shifted as feasibility problems appeared. DEV-009 used synthetic investigations and local Qwen 3 4B. DEV-010 tested FEVER claim verification and retrieval over a public Wikipedia snapshot. DEV-011 tested bounded acquisition within HotpotQA's supplied distractor paragraphs. DEV-012 screened specialist roles, a Critic, and a claim verifier. DEV-013 replayed a structural evidence-state gate over frozen proposals. These are separate studies, not one pooled evaluation of the original hypothesis.

## Evidence that exists

- Small synthetic acquisition runs often requested no follow-up evidence. In the 11 valid decisions of the DEV-009R review, 3 were correct and 2 were judged both correct and supported by the visible evidence.
- The 24-claim FEVER comparison used one local Qwen model and a small public development sample. Its adaptive arm requested no follow-up. The original run had trace-capture defects for two invalid outputs, and later parser corrections do not retroactively repair the original run.
- The HotpotQA DEV-011B study completed 192 assignments across four arms on 48 questions. Model-directed acquisition requested nothing. Structured acquisition executed nine follow-ups, retrieved three annotated support sentences, and yielded no exact-match gain on the 14 requested cases. Fixed-B reached 15/48 exact match and retrieved complete annotated support sets for 30/48; comparisons remain small and exploratory.
- DEV-012A's 12-question multi-agent pilot made real specialist model calls, but role schedules had unequal call counts and do not isolate a multi-agent effect.
- The DEV-012C claim verifier scored 22/24 on 24 authored synthetic fixtures but falsely accepted 2/8 insufficient cases, and both explanations acknowledged evidence gaps. It failed its frozen false-acceptance and verdict-consistency gates.
- DEV-013B reprocessed 48 frozen Fixed-B proposals. The replay was byte-reproducible and found no additional natural-case structural violations. It tested a deterministic software gate, not semantic validity or decision quality.

The historical Elliptic classifier run reports 11,184 labelled test rows (636 illicit, 10,548 licit): gradient boosting average precision 0.603 and Brier 0.036, versus prior-baseline Brier 0.055; sigmoid-calibrated boosting Brier was 0.042 with the same 0.603 average precision. Development average precision was 0.916. These are classifier predictive-probability results, not calibration of agent uncertainty or confidence. Labels are not ground truth for criminal activity.

For DEV-011B, Structured Sufficiency minus Fixed-K reviewer-supported-correctness was −16.7 percentage points, with reported paired 95% bootstrap interval [−27.1, −6.3] pp over 48 questions. Reviewer-supported-correct means both exact-match correct and judged supported by one computational reviewer. This is evidence against that structured policy in this sample. No existing study establishes adaptive or multi-agent performance advantage.

The detailed reports, protocols, and local artifacts are preserved in the archive and in ignored local evaluation/data directories where applicable. The run evidence is useful for engineering diagnosis, but private evaluator artifacts prevent a clean public reproduction of every historical score.

## Validity and limits

The studies generally use one small local model, one run per item, small samples, or authored synthetic fixtures. FEVER and HotpotQA samples are from public development data and may overlap model pretraining. The HotpotQA task supplies candidate paragraphs, so it tests selection and acquisition within a bounded universe, not open-world search. Semantic support judgments were model-based rather than human adjudication. Annotated evidence overlap is not entailment. Local latency is hardware-specific. Protocol changes and scoring corrections mean some figures describe historical executions rather than a final, consistently rerun experiment.

No confidence-calibration study supports treating model confidence as a probability. Structural validation can verify provenance, visibility, and schema properties, but does not prove a claim is supported. Classifier calibration and agent uncertainty calibration are separate questions; the classifier Brier scores do not establish calibrated agent confidence. The original broad efficacy question therefore remains unanswered.

## Novelty and maturity

The code combines established pieces—BM25, local LLM calls, specialist prompts, evidence citations, and selective retrieval. The implementation itself is not a demonstrated scientific novelty. A potentially useful engineering contribution is the explicit separation of retrieval, answer correctness, evidence support, action validity, and resource cost, together with trace-linked structural checks. The existing experiments do not show that this combination improves outcomes.

Current maturity is **research prototype** and **strong portfolio project in potential**, with substantial engineering implementation but mixed scientific evidence. It is not publication-ready. A paper should depend on a new, controlled result with independent assessment, not on the number of prior experiments or the historical publication drafts.
