import comparison from '../data/veyra-comparison.json'
import w3 from '../data/w3-insufficient.json'
import diagnostic from '../data/veyra-diagnostic.json'
import type { CandidateRecord, ComparisonFixture, EvidenceRecord, InvestigationConfiguration, InvestigationFixture, InvestigationResult, JsonRecord, Strategy, TraceEvent } from '../types/records'
export const veyra = comparison as unknown as ComparisonFixture
export const insufficient = w3 as unknown as InvestigationFixture
export const uncertainty = diagnostic as unknown as InvestigationFixture
export const comparisonByStrategy = Object.fromEntries(veyra.results.map(row => [row.configuration.strategy, row])) as unknown as Record<Strategy, {configuration: InvestigationConfiguration; result: InvestigationResult}>
export const getInvestigation = (scenario: 'veyra' | 'w3', strategy: Strategy): {configuration: InvestigationConfiguration; result: InvestigationResult} => scenario === 'w3' ? insufficient : comparisonByStrategy[strategy]
export const round = (value: number | null | undefined, places = 2) => value == null ? 'Unavailable' : value.toFixed(places)
export const fmtTime = (seconds: number | null | undefined) => seconds == null ? 'Unavailable' : `${seconds.toFixed(2)} s`
export const acquiredRound = (evidence: JsonRecord) => evidence.acquired_in_round ?? null
export const retentionStatus = (evidence: JsonRecord) => evidence.retained_in_final_context === true ? 'Retained in final context' : evidence.retained_in_final_context === false ? 'Not retained in final context' : 'Retention status unavailable'
export const visible = (evidence: JsonRecord) => {
  const calls = evidence.reader_visible_in_calls ?? evidence.visible_in_calls
  return Array.isArray(calls) && calls.length > 0
}
export const candidateFor = (result: JsonRecord): CandidateRecord | undefined => result.provisional_candidate ?? result.adaptive_details?.reader_candidate
export const candidateCitationAliases = (result: JsonRecord): string[] => candidateFor(result)?.citation_aliases ?? []
export const citations = (result: JsonRecord): string[] => candidateFor(result)?.operationally_accepted === true ? candidateCitationAliases(result) : []
export const evidenceForDisplay = (result: JsonRecord): EvidenceRecord[] => {
  const candidate = candidateFor(result)
  const aliases = new Map<string, string>((candidate?.citations ?? []).map((id: string, index: number) => [id, candidate?.citation_aliases?.[index] ?? '']))
  return (result.evidence ?? []).map((item: JsonRecord) => ({
    ...item,
    citation_alias: item.citation_alias ?? aliases.get(item.evidence_id) ?? undefined,
    canonical_passage_id: item.canonical_passage_id ?? item.reference?.record_key ?? item.evidence_id,
    source_title: item.source_title ?? undefined,
    acquired_in_round: item.acquired_in_round ?? item.acquired_round ?? null,
    reader_visible_in_calls: item.reader_visible_in_calls ?? item.visible_in_calls ?? [],
    record: { ...(item.record ?? {}), text: item.record?.text ?? item.content ?? undefined },
  }))
}
export const eventsFor = (result: JsonRecord): TraceEvent[] => result.trace ?? []
export const humanizeIdentifier = (value: string) => value.replaceAll('_', ' ').replace(/\b[a-z]/g, letter => letter.toUpperCase())

export function validateFixtureContracts() {
  const strategies = veyra.results.map(row => row.configuration.strategy).sort().join(',')
  if (strategies !== 'entity_conditioned,initial_only,ordinary_continuation') throw new Error('Veyra strategy set is incomplete')
  if (comparisonByStrategy.entity_conditioned.result.answer !== 'Ardent Observatory') throw new Error('Accepted Veyra answer mismatch')
  if (citations(comparisonByStrategy.entity_conditioned.result).join(',') !== 'E9') throw new Error('Veyra citation mismatch')
  if (insufficient.result.answer !== null || insufficient.result.decision !== 'DEFER') throw new Error('W-3 outcome mismatch')
  if ((uncertainty.result.adaptive_details?.requirements?.length ?? 0) !== 4) throw new Error('Diagnostic requirements mismatch')
  if (eventsFor(uncertainty.result).length !== 10) throw new Error('Diagnostic event sequence mismatch')
}
validateFixtureContracts()

export const selectedEntity = (result: JsonRecord): string | null => result.adaptive_details?.selection?.selected_entity ?? result.adaptive_details?.selected_entity ?? result.trace?.find((event: JsonRecord) => event.event === 'entity_selection')?.investigation_summary?.selected_entity ?? null

export const titleForScenario = (s: string) => s === 'w3' ? 'W-3 · Insufficient evidence' : 'Veyra route · Multi-hop'
