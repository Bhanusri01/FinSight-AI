import type {
  AnomalyResponse,
  APPaymentDuplicates,
  APPaymentImport,
  APAnomalyScreen,
  CaseDocument,
  CaseInvestigation,
  CaseWorkflowMetrics,
  CaseStatus,
  CaseUpdate,
  DocumentResult,
  EvaluationResponse,
  InvestigationCase,
  KnowledgeGraph,
  LlmStatus,
  OverviewData,
  ResearchResult,
  SqlResult,
  Vendor,
} from './types'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const isFormData = typeof FormData !== 'undefined' && init?.body instanceof FormData
  const response = await fetch(path, {
    ...init,
    headers: {
      ...(init?.body && !isFormData ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  })
  const text = await response.text()
  let payload: unknown
  try {
    payload = text ? JSON.parse(text) : null
  } catch {
    throw new Error(`The API returned an invalid response (${response.status}).`)
  }
  if (!response.ok) {
    const detail =
      typeof payload === 'object' &&
      payload !== null &&
      'detail' in payload &&
      typeof payload.detail === 'string'
        ? payload.detail
        : response.statusText || 'Request failed.'
    throw new Error(detail)
  }
  return payload as T
}

export const getStatus = () => request<LlmStatus>('/api/status')
export const getOverview = () => request<OverviewData>('/api/overview')
export const postResearch = (question: string) =>
  request<ResearchResult>('/api/research/query', {
    method: 'POST',
    body: JSON.stringify({ question }),
  })
export const searchDocuments = (question: string, generateAnswer: boolean) =>
  request<DocumentResult>('/api/documents/search', {
    method: 'POST',
    body: JSON.stringify({ question, generate_answer: generateAnswer }),
  })
export const querySql = (question: string) =>
  request<SqlResult>('/api/sql/query', {
    method: 'POST',
    body: JSON.stringify({ question }),
  })
export const getAnomalies = (options: {
  limit: number
  offset: number
  flaggedOnly: boolean
  vendorId?: string
  minimumAmount?: number
  maximumAmount?: number
}) => {
  const params = new URLSearchParams({
    limit: String(options.limit),
    offset: String(options.offset),
    flagged_only: String(options.flaggedOnly),
  })
  if (options.vendorId) params.set('vendor_id', options.vendorId)
  if (options.minimumAmount !== undefined) params.set('minimum_amount', String(options.minimumAmount))
  if (options.maximumAmount !== undefined) params.set('maximum_amount', String(options.maximumAmount))
  return request<AnomalyResponse>(`/api/anomalies?${params}`)
}
export const getCases = (status?: CaseStatus) =>
  request<{ cases: InvestigationCase[] }>(`/api/cases${status ? `?status=${encodeURIComponent(status)}` : ''}`)
export const getCase = (caseId: string) => {
  const controller = new AbortController()
  const timeout = window.setTimeout(() => controller.abort(), 15_000)
  return request<InvestigationCase>(`/api/cases/${encodeURIComponent(caseId)}`, {
    signal: controller.signal,
  })
    .catch((cause: unknown) => {
      if (controller.signal.aborted) {
        throw new Error('Loading case details timed out. Check the local API and select the case to retry.')
      }
      throw cause
    })
    .finally(() => window.clearTimeout(timeout))
}
export const getCaseMetrics = () => request<CaseWorkflowMetrics>('/api/metrics/cases')
export const createCase = (transactionId: string) =>
  request<{ case: InvestigationCase; created: boolean }>('/api/cases', {
    method: 'POST',
    body: JSON.stringify({ transaction_id: transactionId }),
  })
export const importApPayments = (filename: string, csvContent: string) =>
  request<{ import: APPaymentImport }>('/api/ap-payments/import', {
    method: 'POST',
    body: JSON.stringify({ filename, csv_content: csvContent }),
  })
export const getApPaymentImports = () =>
  request<{ imports: APPaymentImport[] }>('/api/ap-payments/imports')
export const getDuplicatePaymentCandidates = (batchId?: string) => {
  const query = batchId ? `?batch_id=${encodeURIComponent(batchId)}` : ''
  return request<APPaymentDuplicates>(`/api/ap-payments/duplicates${query}`)
}
export const getApAnomalyScreen = (batchId: string) =>
  request<APAnomalyScreen>(`/api/ap-payments/${encodeURIComponent(batchId)}/anomalies`)
export const createDuplicatePaymentCase = (batchId: string, duplicateId: string) =>
  request<{ case: InvestigationCase; created: boolean }>('/api/cases/duplicate-payment', {
    method: 'POST',
    body: JSON.stringify({ batch_id: batchId, duplicate_id: duplicateId }),
  })
export const createApAnomalyCase = (batchId: string, paymentId: string) =>
  request<{ case: InvestigationCase; created: boolean }>('/api/cases/ap-anomaly', {
    method: 'POST',
    body: JSON.stringify({ batch_id: batchId, payment_id: paymentId }),
  })
export const uploadCaseDocument = (caseId: string, file: File) => {
  const body = new FormData()
  body.append('file', file)
  return request<{ document: CaseDocument; created: boolean }>(
    `/api/cases/${encodeURIComponent(caseId)}/documents`,
    { method: 'POST', body },
  )
}
export const deleteCaseDocument = (caseId: string, documentId: string) =>
  request<{ deleted: boolean }>(
    `/api/cases/${encodeURIComponent(caseId)}/documents/${encodeURIComponent(documentId)}`,
    { method: 'DELETE' },
  )
export const investigateCase = (caseId: string, question: string, allowLlm: boolean) =>
  request<{ investigation: CaseInvestigation }>(
    `/api/cases/${encodeURIComponent(caseId)}/investigate`,
    {
      method: 'POST',
      body: JSON.stringify({ question, allow_llm: allowLlm }),
    },
  )
export const updateCase = (caseId: string, updates: CaseUpdate) =>
  request<InvestigationCase>(`/api/cases/${encodeURIComponent(caseId)}`, {
    method: 'PATCH',
    body: JSON.stringify(updates),
  })
export const getEvaluation = () => request<EvaluationResponse>('/api/evaluation/latest')
export const getVendors = () => request<Vendor[]>('/api/knowledge-graph/vendors')
export const getKnowledgeGraph = (vendorId: string) =>
  request<KnowledgeGraph>(`/api/knowledge-graph/${encodeURIComponent(vendorId)}`)
