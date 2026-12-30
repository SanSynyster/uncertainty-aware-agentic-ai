import { describe, expect, it } from 'vitest'
import { ua009b } from '../src/data/research-results'
import { comparisonByStrategy, eventsFor, getInvestigation, insufficient, uncertainty, veyra, visible, citations, candidateCitationAliases, evidenceForDisplay, fmtTime, retentionStatus } from '../src/utilities/data'

describe('recorded fixture contracts', () => {
  it('distinguishes explicit retention from missing retention', () => {
    expect(retentionStatus({retained_in_final_context:true})).toBe('Retained in final context')
    expect(retentionStatus({retained_in_final_context:false})).toBe('Not retained in final context')
    expect(retentionStatus({retained_in_final_context:null})).toBe('Retention status unavailable')
    expect(retentionStatus({})).toBe('Retention status unavailable')
    const diagnosticRoute = uncertainty.result.evidence.find(item => item.reference.record_key === 'fiction-route-002')
    expect(retentionStatus(diagnosticRoute)).toBe('Retention status unavailable')
  })
  it('retains all Veyra strategies and their recorded resources', () => {
    expect(Object.keys(comparisonByStrategy).sort()).toEqual(['entity_conditioned', 'initial_only', 'ordinary_continuation'])
    expect(comparisonByStrategy.initial_only.result.resource_usage.tokens).toBe(575)
    expect(comparisonByStrategy.ordinary_continuation.result.resource_usage.tokens).toBe(756)
    expect(comparisonByStrategy.entity_conditioned.result.resource_usage.tokens).toBe(732)
    expect(comparisonByStrategy.entity_conditioned.result.resource_usage.model_calls).toBe(1)
    expect(comparisonByStrategy.entity_conditioned.result.answer).toBe('Ardent Observatory')
    expect(comparisonByStrategy.entity_conditioned.result.decision).toBe('ACT')
  })
  it('resolves canonical evidence and preserves E9-only answer citation', () => {
    const result = comparisonByStrategy.entity_conditioned.result
    const route = result.evidence.find((item: any) => item.citation_alias === 'E3')
    const observatory = result.evidence.find((item: any) => item.citation_alias === 'E9')
    expect(route.canonical_passage_id).toBe('fiction-route-001')
    expect(route.record.text).toContain('Nilo Venn')
    expect(observatory.record.text).toContain('Ardent Observatory')
    expect(visible(route)).toBe(true)
    expect(citations(result)).toEqual(['E9'])
  })
  it('keeps W-3 unavailable and maps only the initial-only result', () => {
    expect(getInvestigation('w3', 'entity_conditioned')).toBe(insufficient)
    expect(insufficient.result.question).toContain('sensor W-3')
    expect(insufficient.result.answer).toBeNull()
    expect(insufficient.result.decision).toBe('DEFER')
    expect(insufficient.result.evidence).toHaveLength(8)
    expect(citations(insufficient.result)).toEqual([])
    expect(candidateCitationAliases(insufficient.result)).toEqual(['E1', 'E2', 'E4'])
    const evidence = evidenceForDisplay(insufficient.result)
    expect(evidence.find(item => item.citation_alias === 'E1')?.canonical_passage_id).toBe('memo-010')
    expect(evidence.find(item => item.citation_alias === 'E1')?.record?.text).toContain('no later battery')
  })
  it('preserves diagnostic assessment, resource totals and event order', () => {
    const result = uncertainty.result
    expect(result.adaptive_details.requirements).toHaveLength(4)
    expect(result.adaptive_details.coverage.map((item: any) => item.status)).toEqual(['supported', 'supported', 'unsupported', 'unsupported'])
    expect(result.resource_usage.model_calls).toBe(4)
    expect(result.resource_usage.uncertainty_assessment_calls).toBe(2)
    expect(result.resource_usage.tokens).toBe(2198)
    expect(uncertainty.configuration.resource_budget).toEqual({model_calls: 5, operations: 12, seconds: 600, tokens: 24000})
    expect(result.resource_usage.budget_tool_calls_used).toBe(6)
    expect(result.resource_usage.budget.max_tool_calls).toBe(12)
    expect(uncertainty.configuration.resource_budget.operations).toBe(12)
    expect(result.resource_usage.operations_used).toBeUndefined()
    expect(fmtTime(result.elapsed_seconds)).toBe('56.61 s')
    expect(eventsFor(result).map((event: any) => event.event)).toEqual(['tool_call','decision','adaptive_retrieval_detail','model_call','model_call','model_call','tool_call','decision','adaptive_retrieval_detail','model_call'])
    expect(result.decision).toBe('DEFER')
    const records = new Map(result.evidence.map(item => [item.evidence_id, item]))
    const [r1, r2] = result.adaptive_details.coverage
    expect(r1.evidence_ids.map((id: string) => records.get(id)?.reference.record_key)).toEqual(['fiction-route-002','fiction-route-006','fiction-route-011','fiction-route-009','fiction-route-001','fiction-route-010'])
    expect(r2.evidence_ids.map((id: string) => records.get(id)?.reference.record_key)).toEqual(['fiction-route-001'])
    expect(evidenceForDisplay(result).find(item => item.canonical_passage_id === 'fiction-route-001')?.record?.text).toContain('does not name the observatory')
  })
  it('uses recorded comparison data rather than recalculating measurements', () => {
    expect(veyra.results.map(row => row.result.elapsed_seconds)).toEqual([12.709174999967217,11.92260991607327,11.4952214169316])
  })
})

describe('UA-009B research display values', () => {
  it('keeps the 400-question primary endpoint and 460-question resource scope distinct', () => {
    expect(ua009b.bridgeQuestions).toBe(400)
    expect(ua009b.fullQuestions).toBe(460)
    expect(ua009b.comparisonQuestions).toBe(60)
    expect(ua009b.ordinary.tokenF1).toBe(0.48675209)
    expect(ua009b.entityConditioned.tokenF1).toBe(0.53493842)
    expect(ua009b.pairedF1Difference).toBe(0.04818633)
    expect(ua009b.groupedBootstrap95).toEqual({lower: 0.026057, upper: 0.071934})
    expect(ua009b.ordinary.tokens).toBe(530261)
    expect(ua009b.entityConditioned.tokens).toBe(530506)
    expect(ua009b.ordinary.summedElapsedSeconds).toBe(7857.14)
    expect(ua009b.entityConditioned.summedElapsedSeconds).toBe(8101.56)
  })
})
