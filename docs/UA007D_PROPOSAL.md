# UA-007D — Prospective evidence-conditioned retrieval confirmation protocol

This document preserves the design that was prospectively frozen before UA-007D retrieval scoring. The executable methods, configuration, population and corpus manifests were frozen together in the historical research record. Retrieval then completed without model inference. A scoring defect discovered after the run makes UA-007D invalid as prospective confirmation; separately versioned corrected metrics are descriptive, not confirmatory. See [UA007D_CONFIRMATION.md](UA007D_CONFIRMATION.md) for the execution record and corrected analysis.

## Fresh population and shared corpus

Target 400 fresh development questions: 300 bridge and 100 comparison. Select by the frozen deterministic hash procedure from the remaining eligible population. Before execution, independently verify exact ID and normalized-title exclusions against every previously exposed development/diagnostic/reader population, plus reserved calibration/internal-test identities. Report actual eligible counts and title overlap; do not relax exclusions if target counts are unavailable.

Construct a pooled supplied-context corpus of approximately 4,000 question contexts. Include all 400 selected questions' complete supplied distractor contexts, plus a deterministic eligible background sample. Include complete contexts without selecting individual passages using support labels. Exclude reserved material. Before any score is inspected, map and verify complete annotated-support availability for every selected question. If any support identity is unmapped or support availability is incomplete, stop and diagnose the preparation defect before scoring. This remains a pooled-context benchmark, not open-domain Wikipedia retrieval.

## Frozen methods and safeguards

All methods use the same shared corpus, BM25 settings, initial eight passages, and three additional unique passage budget:

1. Ordinary BM25 continuation.
2. Simple first-matching-undiscovered-title retrieval.
3. Corrected UA-007C principal evidence-conditioned entity selector.
4. Deterministic question-only reformulation.

No gold answer, support label, unseen passage content, or reference document identity enters candidate extraction, selection, query construction, or ranking. Preserve source-title indexing behavior from corrected UA-007C—titles occur in formatted passage text and title metadata—unless a concrete implementation defect is established before scoring. All comparators must index identically. Require an end-to-end nonblank evidence-text entity-discovery test and canonical reserved-title exclusion test. Keep initial/additional evidence identities, ranking, duplicate handling and shortfalls auditable. Preserve original and corrected score outputs separately if any defect is discovered.

## Progression rule and decision

Primary outcomes are bridge additional annotated support, newly complete questions, and paired normalized support recall. Use source-document-group bootstrap intervals with a frozen seed/resample count. Comparison outcomes are reported separately.

Proposed progression requirements for bridge questions:

- At least 15 more newly complete investigations than ordinary continuation.
- The paired bridge support-recall bootstrap interval is entirely above zero.
- Positive completion gains are distributed across multiple questions; report the full per-question gain/loss distribution.
- Gains occur across at least ten distinct connected source-document groups. A gaining group is a connected group, formed by the existing transitive source-title grouping method, containing at least one question newly complete under the entity method and not newly complete under ordinary continuation.
- No more than three net lost comparison completions. This is a deployment-safeguard condition and also a formal progression gate; a larger loss blocks progression even if bridge results pass.

The advanced selector replaces the simple rule only if it completes at least six more bridge questions than the simple selector under the same budget. Otherwise prefer the simpler rule for any subsequent integration proposal. These are practical engineering thresholds, not power-calculated significance thresholds. Freeze them before fresh scoring and do not change them afterward. A pass would justify a later bounded progressive-Investigator proposal; it would not establish answer-quality benefit, semantic sufficiency, or live-agent efficiency.

The executable protocol must freeze the exact corpus context count, deterministic population hash salt/seed, bootstrap seed, bootstrap resample count, and identities (commit hashes) of every executable method together with the configuration before scoring. It must also preserve the corrected UA-007C evidence-text integration and canonical reserved-title checks.
