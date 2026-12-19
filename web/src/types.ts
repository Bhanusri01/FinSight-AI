export type LlmStatus = {
  provider: string
  available: boolean
  model: string
  openai_model: string
  text_to_sql_model: string
  gemini_model?: string
  timeout_seconds: number
  max_retries: number
  key_source: string
}

export type OverviewData = {
  counts: {
    transaction_count: number
    payment_amount: number
    vendor_count: number
    payment_count: number
  }
  cash: Array<Record<string, string | number>>
  transactions: Array<Record<string, string | number>>
  statuses: Array<{ status: string; record_count: number }>
  payment_trend: Array<{ month: string; payment_status: string; amount_total: number }>
  anomalies: { scored: number; flagged: number; model_version: string }
}

export type EvidenceChunk = {
  text: string
  source: string
  page: number | string
  similarity?: number
}

export type ResearchResult = {
  question?: string
  execution_id?: string
  final_answer?: string
  selected_agents?: string[]
  execution_status?: string
  execution_trace?: Record<string, unknown>
  agent_status?: Record<string, string>
  agent_durations_ms?: Record<string, number>
  agent_llm_metrics?: Record<string, Record<string, unknown>>
  verification_findings?: string[]
  warnings?: string[]
  errors?: string[]
  rag_results?: {
    answer?: string
    chunks?: EvidenceChunk[]
    citations?: Array<{ source: string; page: number | string }>
  }
  sql_result?: {
    generated_sql?: string
    validation_status?: string
    execution_status?: string
    result_count?: number
    result_rows?: Array<Record<string, unknown>>
    error_message?: string
    explanation?: string
  }
  ml_results?: {
    row_count?: number
    flagged_count?: number
    model_version?: string
    caveat?: string
    findings?: Array<Record<string, unknown>>
  }
}

export type DocumentResult = {
  answer?: string | null
  chunks: EvidenceChunk[]
  citations?: Array<{ source: string; page: number | string }>
  generation_status?: string
  generation_error?: string
  generation_metrics?: { latency_ms?: number; total_tokens?: number }
}

export type SqlResult = {
  original_question?: string
  generated_sql?: string
  validation_status?: string
  execution_status?: string
  result_count?: number
  result_rows?: Array<Record<string, unknown>>
  error_message?: string
  explanation?: string
  truncated?: boolean
  generation_metrics?: { latency_ms?: number; total_tokens?: number }
}

export type AnomalyRecord = {
  transaction_id: string
  vendor_id: string
  transaction_date?: string | null
  transaction_type?: string
  amount: number
  currency?: string
  status?: string
  predicted_anomaly: boolean
  anomaly_score: number
  explanation?: string
  [key: string]: unknown
}

export type AnomalyResponse = {
  available: boolean
  total: number
  filtered: number
  flagged: number
  items: AnomalyRecord[]
  metadata: Record<string, unknown>
  limit?: number
  offset?: number
}

export type Vendor = {
  vendor_id: string
  vendor_name: string
  category: string
}

export type GraphNode = {
  node_id: string
  label: string
  kind: string
}

export type GraphEdge = {
  source: string
  target: string
  relationship: string
  record_count: number | null
  total_amount: number | null
  currency: string | null
}

export type KnowledgeGraph = {
  nodes: GraphNode[]
  edges: GraphEdge[]
}

export type EvaluationResponse = {
  report: Record<string, unknown> | null
  filename: string | null
}

export type CaseStatus = 'new' | 'under_review' | 'escalated' | 'resolved' | 'dismissed'
export type CaseActionability = 'actionable' | 'not_actionable' | 'needs_more_info'
export type DuplicateFindingVerdict = 'confirmed_duplicate' | 'legitimate_payment'

export type CaseEvent = {
  event_id: number
  event_type: string
  actor: string
  details: Record<string, unknown>
  created_at: string
}

export type InvestigationCase = {
  case_id: string
  transaction_id: string
  source_type: 'anomaly' | 'duplicate_payment'
  source_key: string
  actionability: CaseActionability | null
  finding_verdict: DuplicateFindingVerdict | null
  status: CaseStatus
  assigned_to: string | null
  evidence: Record<string, unknown>
  created_at: string
  updated_at: string
  events?: CaseEvent[]
  documents?: CaseDocument[]
  latest_investigation?: CaseInvestigation | null
}

export type CaseDocument = {
  document_id: string
  case_id: string
  filename: string
  content_sha256: string
  page_count: number
  extracted_characters: number
  uploaded_at: string
}

export type CaseInvestigationReport = {
  summary: string
  deterministic_summary?: string
  findings: Array<Record<string, unknown>>
  anomaly_analysis?: {
    status: string
    row_count: number
    flagged_count: number
    model_version?: string
    caveat?: string
    related_findings?: Array<Record<string, unknown>>
    findings?: Array<Record<string, unknown>>
  }
  sql_result?: {
    status?: string
    original_question?: string
    generated_sql?: string
    validation_status?: string
    execution_status?: string
    result_count?: number
    result_rows?: Array<Record<string, unknown>>
    error_message?: string | null
    explanation?: string
    scope_note?: string
  }
  llm_summary?: {
    status: string
    answer: string
    error?: string | null
    metrics?: Record<string, unknown>
  }
  document_passages: Array<{
    source: string
    page: number
    similarity?: number
    matched_identifiers: string[]
    matched_topics: string[]
    excerpt: string
  }>
  review_questions: string[]
  warnings: string[]
  execution_status: string
  execution_trace: {
    execution_status: string
    agent_status: Record<string, string>
    agent_durations_ms: Record<string, number>
  }
}

export type CaseInvestigation = {
  run_id: string
  created_at: string
  report: CaseInvestigationReport
}

export type CaseWorkflowMetrics = {
  total_cases: number
  open_cases: number
  closed_cases: number
  closure_rate: number | null
  actionability: {
    rated_cases: number
    actionable_cases: number
    not_actionable_cases: number
    needs_more_info_cases: number
    decisive_ratings: number
    actionable_rate: number | null
  }
  duplicate_review: {
    reviewed_candidates: number
    confirmed_duplicates: number
    legitimate_payments: number
    precision_among_reviewed_candidates: number | null
    recall: number | null
    recall_limitation: string
  }
  resolution_time: {
    sample_count: number
    average_hours: number | null
  }
  report_time_saved_minutes: number | null
  report_time_saved_limitation: string
}

export type APPaymentImport = {
  batch_id: string
  filename: string
  content_sha256: string
  row_count: number
  imported_at: string
  stored_payment_count?: number
  created?: boolean
  duplicate_group_count?: number
}

export type DuplicatePaymentGroup = {
  duplicate_id: string
  batch_id: string
  vendor_id: string
  invoice_number: string
  invoice_date: string
  amount: string
  currency: string
  payment_count: number
  possible_duplicate_amount: string
  rule_checks: Array<{ field: string; matched: boolean; value: string }>
  vendor_history: {
    record_count: number
    payment_status_counts: Record<string, number>
    paid_amount_by_currency: Record<string, string>
  }
  same_invoice_records: Array<{
    payment_id: string
    invoice_date: string
    payment_date: string | null
    amount: string
    currency: string
    payment_status: string
  }>
  same_invoice_records_truncated: boolean
  payments: Array<{
    payment_id: string
    payment_date: string
    payment_status: string
  }>
  interpretation: string
}

export type APPaymentDuplicates = {
  latest_import: APPaymentImport | null
  duplicate_groups: DuplicatePaymentGroup[]
}

export type APAnomalyFinding = {
  payment_id: string
  vendor_id: string
  invoice_number: string
  amount: number
  currency: string
  payment_status: string
  anomaly_score: number
  vendor_history_median_amount: number
  vendor_history_payment_count: number
  explanation: string
}

export type APAnomalyScreen = {
  status: string
  batch_id: string
  row_count: number
  flagged_count: number
  model_version: string
  contamination: number
  findings: APAnomalyFinding[]
  caveat: string
}

export type CaseUpdate = {
  status?: CaseStatus
  actionability?: CaseActionability | null
  finding_verdict?: DuplicateFindingVerdict | null
  assigned_to?: string | null
  comment?: string
}
