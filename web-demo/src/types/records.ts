export type JsonRecord = Record<string, any>
export type Strategy = 'initial_only' | 'ordinary_continuation' | 'entity_conditioned'
export type View = 'overview' | 'investigate' | 'evidence' | 'trace' | 'compare' | 'uncertainty' | 'research'
export interface InvestigationConfiguration extends JsonRecord {
  strategy: string
  model?: string
  initial_passages?: number
  additional_passages?: number
  max_calls?: number | null
  max_operations?: number | null
  max_seconds?: number | null
  max_tokens?: number | null
  resource_budget?: { model_calls?: number; operations?: number; seconds?: number; tokens?: number }
}
export interface EvidenceRecord extends JsonRecord {
  evidence_id?: string
  canonical_passage_id?: string
  citation_alias?: string
  source_title?: string
  source_document_identity?: string
  acquired_in_round?: number | null
  acquired_round?: number | null
  reader_visible_in_calls?: number[]
  visible_in_calls?: number[]
  content?: string
  model_visible_in_calls?: number[]
  retained_in_final_context?: boolean | null
  retrieval_score?: number | null
  score_status?: string
  record?: JsonRecord & { text?: string; source_title?: string }
}
export interface TraceEvent extends JsonRecord {
  event: string
  purpose?: string
  actor: string
  iteration?: number | null
  query?: string | null
  decision?: string | null
  validation_outcome?: string | null
  acquisition_round?: number | null
  evidence_count?: number | null
  evidence_ids?: string[]
  provider_invoked?: boolean | null
  provider_response_received?: boolean | null
  input_tokens?: number | null
  output_tokens?: number | null
  total_tokens?: number | null
}
export interface CandidateRecord extends JsonRecord {
  answer?: string | null
  candidate_status?: string
  validation_status?: string
  operationally_accepted?: boolean
  citation_aliases?: string[]
}
export interface ResourceUsage extends JsonRecord {
  tokens: number
  model_calls: number
  answer_model_calls?: number
  uncertainty_assessment_calls?: number
  elapsed_seconds?: number
  evidence_count?: number
  initial_evidence_count?: number
  additional_evidence_count?: number
  reader_visible_evidence_count?: number
  budget_tool_calls_used?: number
  budget: JsonRecord
}
export interface InvestigationResult extends JsonRecord {
  answer: string | null
  decision: string
  question: string
  strategy?: string
  elapsed_seconds: number
  evidence: EvidenceRecord[]
  trace: TraceEvent[]
  resource_usage: ResourceUsage
  provisional_candidate?: CandidateRecord
  adaptive_details?: JsonRecord & {
    reader_candidate?: CandidateRecord
    requirements?: JsonRecord[]
    coverage?: JsonRecord[]
    initial_candidate?: CandidateRecord
    follow_up_candidate?: CandidateRecord
    candidate_transition?: JsonRecord
    selection?: JsonRecord
  }
}
export interface ComparisonFixture {
  question: string
  results: Array<{ configuration: InvestigationConfiguration; result: InvestigationResult }>
}
export interface InvestigationFixture { configuration: InvestigationConfiguration; result: InvestigationResult }
export const strategyLabels: Record<Strategy, string> = { initial_only: 'Initial-only', ordinary_continuation: 'Ordinary continuation', entity_conditioned: 'Entity-conditioned' }
export const viewLabels: Record<View, string> = { overview: 'Overview', investigate: 'Investigate', evidence: 'Evidence', trace: 'Execution Trace', compare: 'Compare', uncertainty: 'Uncertainty Lab', research: 'Research Results' }
