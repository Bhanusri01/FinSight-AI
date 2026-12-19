import { lazy, Suspense, useCallback, useEffect, useMemo, useState, type FormEvent, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  Banknote,
  BarChart3,
  BookOpenText,
  Bot,
  CircleHelp,
  Clock3,
  ClipboardList,
  Database,
  FileSpreadsheet,
  FileSearch,
  FileText,
  Filter,
  Gauge,
  Layers3,
  Network,
  Play,
  RefreshCw,
  Search,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react'
import {
  getAnomalies,
  getApAnomalyScreen,
  getApPaymentImports,
  getCase,
  getCases,
  getCaseMetrics,
  getDuplicatePaymentCandidates,
  getEvaluation,
  getKnowledgeGraph,
  getOverview,
  getStatus,
  getVendors,
  createCase,
  createDuplicatePaymentCase,
  createApAnomalyCase,
  deleteCaseDocument,
  investigateCase,
  importApPayments,
  postResearch,
  querySql,
  searchDocuments,
  uploadCaseDocument,
  updateCase,
} from './api'
import {
  DataTable,
  EmptyState,
  ErrorState,
  LoadingState,
  MetricCard,
  PageHeader,
  Panel,
} from './components'
import { formatAmount, formatInteger, formatValue } from './format'
import type {
  AnomalyRecord,
  AnomalyResponse,
  APPaymentDuplicates,
  APPaymentImport,
  APAnomalyScreen,
  CaseActionability,
  CaseWorkflowMetrics,
  CaseStatus,
  CaseUpdate,
  DocumentResult,
  EvaluationResponse,
  GraphNode,
  KnowledgeGraph,
  LlmStatus,
  DuplicatePaymentGroup,
  DuplicateFindingVerdict,
  InvestigationCase,
  OverviewData,
  ResearchResult,
  SqlResult,
  Vendor,
} from './types'

const DataVisualizations = lazy(() => import('./charts'))

function useLoad<T>(loader: () => Promise<T>) {
  const [request, setRequest] = useState<{
    loader: () => Promise<T>
    data: T | null
    loading: boolean
    error: string | null
  }>({ loader, data: null, loading: true, error: null })
  const [localError, setLocalError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    Promise.resolve()
      .then(loader)
      .then((value) => { if (active) setRequest({ loader, data: value, loading: false, error: null }) })
      .catch((cause: unknown) => {
        if (active) setRequest({
          loader,
          data: null,
          loading: false,
          error: cause instanceof Error ? cause.message : 'The request could not be completed.',
        })
      })
    return () => { active = false }
  }, [loader])

  const current = request.loader === loader
  return {
    data: current ? request.data : null,
    loading: !current || request.loading,
    error: localError ?? (current ? request.error : null),
    setError: setLocalError,
  }
}

export function OverviewPage() {
  const { data, loading, error } = useLoad<OverviewData>(getOverview)
  const [selectedCurrency, setSelectedCurrency] = useState('')
  const currencies = useMemo(
    () => [...new Set((data?.transactions ?? []).map((row) => String(row.currency)))],
    [data],
  )
  const currency = currencies.includes(selectedCurrency) ? selectedCurrency : currencies[0] ?? ''

  return (
    <>
      <PageHeader
        eyebrow="AP EXCEPTION INVESTIGATION · LOCAL DEMO"
        title="Overview"
        description="FinSight’s main workflow is investigating and resolving AP payment exceptions. The ledger, RAG, and SQL workspaces remain available as supporting tools."
        actions={<span className="live-tag"><span className="status-dot online" /> Local workspace</span>}
      />
      {loading && <LoadingState label="Loading your financial overview" />}
      {error && <ErrorState message={error} />}
      {data && (
        <>
          <div className="welcome-strip">
            <div className="welcome-icon"><Sparkles size={18} /></div>
            <div>
              <strong>Start with a payment that needs review.</strong>
              <p>Upload an AP snapshot, check for duplicate or unusual payments, gather invoice or policy evidence, then record a human decision.</p>
            </div>
            <Link to="/cases" className="button button-primary">Open Case Review <ArrowRight size={15} /></Link>
          </div>

          <div className="metric-grid">
            <MetricCard label="Transactions" value={formatInteger(data.counts.transaction_count)} note="In the local ledger" icon={<ArrowUpRight size={18} />} tone="blue" />
            <MetricCard label="Payments recorded" value={formatInteger(data.counts.payment_count)} note="Across all statuses" icon={<Banknote size={18} />} tone="teal" />
            <MetricCard label="Active vendors" value={formatInteger(data.counts.vendor_count)} note="Vendor directory" icon={<Layers3 size={18} />} tone="violet" />
            <MetricCard label="Potential anomalies" value={formatInteger(data.anomalies.flagged)} note={`${formatInteger(data.anomalies.scored)} scored · not confirmed fraud`} icon={<AlertTriangle size={18} />} tone="amber" />
          </div>

          <div className="content-grid overview-main-grid">
            <Suspense fallback={<LoadingState label="Loading chart widgets" />}>
              <DataVisualizations type="overview" data={data} currency={currency} currencies={currencies} onCurrencyChange={setSelectedCurrency} />
            </Suspense>

            <Panel title="Supporting ledger sample" subtitle="Synthetic SQLite data · separate from Case Review uploads">
              <div className="status-list">
                {(data.statuses ?? []).map((item) => (
                  <div className="status-row" key={item.status}>
                    <span className={`status-color status-${item.status.toLowerCase()}`} />
                    <span className="status-row-label">{item.status}</span>
                    <strong>{formatInteger(item.record_count)}</strong>
                    <span className="status-row-percent">
                      {data.counts.transaction_count
                        ? `${((item.record_count / data.counts.transaction_count) * 100).toFixed(1)}%`
                        : '—'}
                    </span>
                  </div>
                ))}
                <div className="dataset-note">
                  <Database size={16} />
                  <span>Displayed amounts retain their dataset currency or units.</span>
                </div>
              </div>
            </Panel>
          </div>

          <Panel title="Supporting workspaces" subtitle="These remain available; their sample data is not automatically merged into AP cases">
            <div className="quick-links">
              <QuickLink to="/assistant" icon={<Sparkles size={18} />} title="Financial Assistant" copy="Research the existing ledger and RBI reports" />
              <QuickLink to="/documents" icon={<BookOpenText size={18} />} title="Research RBI reports" copy="Search cited passages by page" />
              <QuickLink to="/sql" icon={<Database size={18} />} title="Ask the ledger" copy="Generate guarded read-only SQL" />
              <QuickLink to="/anomalies" icon={<ShieldCheck size={18} />} title="Review risk signals" copy="Inspect saved model scores" />
              <QuickLink to="/evaluation" icon={<Gauge size={18} />} title="See evaluations" copy="Understand measured performance" />
            </div>
          </Panel>
        </>
      )}
    </>
  )
}

function QuickLink({ to, icon, title, copy }: { to: string; icon: ReactNode; title: string; copy: string }) {
  return (
    <Link to={to} className="quick-link">
      <div className="quick-link-icon">{icon}</div>
      <div><strong>{title}</strong><span>{copy}</span></div>
      <ArrowRight size={15} />
    </Link>
  )
}

type ChatMessage = { question: string; result: ResearchResult }

const promptIdeas = [
  { label: 'Analyze payment patterns', question: 'Show the top 5 vendors by payment amount.' },
  { label: 'Research an RBI report', question: 'What did the RBI report say about the surplus?' },
  { label: 'Explore risk signals', question: 'Find unusual transactions and explain the strongest signals.' },
]

export function AssistantPage({ onRun }: { onRun: (result: ResearchResult) => void }) {
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function submit(value = question) {
    const trimmed = value.trim()
    if (!trimmed || pending) return
    setQuestion('')
    setError(null)
    setPending(true)
    try {
      const result = await postResearch(trimmed)
      setMessages((previous) => [...previous, { question: trimmed, result }])
      onRun(result)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The assistant request could not be completed.')
    } finally {
      setPending(false)
    }
  }

  return (
    <>
      <PageHeader eyebrow="MULTI-AGENT RESEARCH" title="AI assistant" description="Ask one question across RBI reports, the financial ledger, and saved anomaly signals." />
      <div className="assistant-layout">
        <div className="assistant-main">
          {!messages.length && (
            <div className="assistant-intro">
              <div className="assistant-orb"><Sparkles size={22} /></div>
              <h2>What would you like to understand?</h2>
              <p>FinSight routes your question to the relevant tools and shows the evidence it used.</p>
              <div className="prompt-grid">
                {promptIdeas.map((prompt) => (
                  <button className="prompt-card" key={prompt.label} onClick={() => void submit(prompt.question)}>
                    <span>{prompt.label}</span>
                    <strong>{prompt.question}</strong>
                    <ArrowUpRight size={15} />
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map(({ question: asked, result }, index) => (
            <div className="conversation-pair" key={`${asked}-${index}`}>
              <div className="user-message"><div className="user-avatar">B</div><span>{asked}</span></div>
              <div className="assistant-message">
                <div className="assistant-message-icon"><Sparkles size={15} /></div>
                <div className="assistant-message-body">
                  <div className="answer-text">{result.final_answer || 'No answer was returned.'}</div>
                  <div className="agent-chips">
                    {(result.selected_agents ?? []).map((agent) => <span className="agent-chip" key={agent}><span className="status-dot online" />{agent}</span>)}
                    <span className={`run-status status-badge-${result.execution_status ?? 'unknown'}`}>{result.execution_status ?? 'status unavailable'}</span>
                  </div>
                  <AssistantEvidence result={result} />
                </div>
              </div>
            </div>
          ))}
          {pending && <div className="assistant-pending"><span className="typing-indicator"><i /><i /><i /></span><span>Routing question and gathering evidence…</span></div>}
          {error && <ErrorState message={error} />}
        </div>

        <aside className="assistant-side">
          <div className="assistant-side-card">
            <div className="side-card-icon"><ShieldCheck size={17} /></div>
            <strong>Evidence first</strong>
            <p>Answers should be grounded in retrieved passages or database results. Check the source before acting.</p>
          </div>
          <div className="assistant-side-card muted-card">
            <div className="side-card-heading"><Clock3 size={15} /><strong>Available tools</strong></div>
            <div className="tool-list">
              <span><BookOpenText size={14} /> RBI report retrieval</span>
              <span><Database size={14} /> Guarded SQL analysis</span>
              <span><AlertTriangle size={14} /> Anomaly signals</span>
            </div>
          </div>
          <div className="assistant-note">Results are generated locally through the FinSight API. Model output may be incomplete; verify important claims.</div>
        </aside>
      </div>

      <form className="composer" onSubmit={(event) => { event.preventDefault(); void submit() }}>
        <div className="composer-input-wrap">
          <Sparkles size={17} />
          <input value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a question about reports, payments or risks…" aria-label="Ask the AI assistant" />
          <span className="composer-shortcut">Enter ↵</span>
        </div>
        <button className="button button-primary composer-submit" disabled={!question.trim() || pending} aria-label="Send question">
          {pending ? <RefreshCw size={16} className="spin" /> : <Send size={16} />}
        </button>
      </form>
    </>
  )
}

function AssistantEvidence({ result }: { result: ResearchResult }) {
  const [expanded, setExpanded] = useState(false)
  const chunks = result.rag_results?.chunks ?? []
  const sql = result.sql_result
  const ml = result.ml_results
  const findings = result.verification_findings ?? []
  const errors = [...(result.errors ?? []), ...(result.warnings ?? [])]
  if (!chunks.length && !sql && !ml && !findings.length && !errors.length) return null
  return (
    <div className="evidence-drawer">
      <button className="evidence-toggle" onClick={() => setExpanded((value) => !value)}>
        <FileSearch size={14} /> {chunks.length + (sql ? 1 : 0) + (ml ? 1 : 0)} evidence sources
        <ChevronDownIcon open={expanded} />
      </button>
      {expanded && (
        <div className="evidence-content">
          {findings.map((finding) => <p className="evidence-finding" key={finding}><ShieldCheck size={14} />{finding}</p>)}
          {chunks.map((chunk, index) => (
            <div className="evidence-card" key={`${chunk.source}-${chunk.page}-${index}`}>
              <div><BookOpenText size={14} /><strong>{chunk.source}</strong><span>Page {chunk.page}</span></div>
              <p>{chunk.text}</p>
              {typeof chunk.similarity === 'number' && <small>Relevance {chunk.similarity.toFixed(3)}</small>}
            </div>
          ))}
          {sql && (
            <div className="evidence-card">
              <div><Database size={14} /><strong>Ledger query</strong><span>{sql.validation_status ?? 'not validated'}</span></div>
              {sql.generated_sql && <pre>{sql.generated_sql}</pre>}
              {sql.result_rows && <DataTable rows={sql.result_rows} compact />}
            </div>
          )}
          {ml && (
            <div className="evidence-card">
              <div><AlertTriangle size={14} /><strong>Anomaly signals</strong><span>{formatInteger(ml.flagged_count)} flagged</span></div>
              {ml.caveat && <p>{ml.caveat}</p>}
              {ml.findings?.length ? <DataTable rows={ml.findings} compact /> : null}
            </div>
          )}
          {errors.map((item, index) => <p className="evidence-warning" key={`${item}-${index}`}>{item}</p>)}
        </div>
      )}
    </div>
  )
}

function ChevronDownIcon({ open }: { open: boolean }) {
  return <span className={`chevron-small${open ? ' rotated' : ''}`}>⌄</span>
}

export function DocumentsPage() {
  const [status, setStatus] = useState<LlmStatus | null>(null)
  const [question, setQuestion] = useState('')
  const [generateAnswer, setGenerateAnswer] = useState(true)
  const [result, setResult] = useState<DocumentResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    getStatus().then(setStatus).catch((cause: unknown) => setError(
      cause instanceof Error ? cause.message : 'Provider status could not be loaded.',
    ))
  }, [])

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!question.trim()) {
      setError('Enter a question to search the indexed documents.')
      return
    }
    setError(null)
    setResult(null)
    setLoading(true)
    try {
      setResult(await searchDocuments(question.trim(), generateAnswer && Boolean(status?.available)))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Document search could not be completed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <PageHeader eyebrow="RESEARCH LIBRARY" title="Document research" description="Search indexed RBI reports, inspect the matching passages, and follow every answer back to its source page." />
      <div className="document-banner">
        <div className="document-banner-icon"><BookOpenText size={19} /></div>
        <div><strong>Page-level evidence</strong><p>The local document index is read-only. Searching never triggers re-indexing.</p></div>
        <div className={`availability-pill ${status?.available ? 'available' : ''}`}><span className={`status-dot ${status?.available ? 'online' : ''}`} />{status?.available ? `${status.provider} generation ready` : 'Retrieval only'}</div>
      </div>

      <Panel title="Search the RBI library" subtitle="Be specific about the topic, period or measure you need.">
        <form className="search-form" onSubmit={(event) => void submit(event)}>
          <div className="search-input-wrap"><Search size={18} /><input value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="e.g. How did the RBI balance sheet change in 2025–26?" aria-label="Document research question" /></div>
          <button className="button button-primary" disabled={loading}><Search size={15} /> Search reports</button>
          <label className={`toggle-row ${!status?.available ? 'toggle-disabled' : ''}`} title={!status?.available ? 'Configure an LLM provider to generate an answer.' : undefined}>
            <input type="checkbox" checked={generateAnswer} disabled={!status?.available} onChange={(event) => setGenerateAnswer(event.target.checked)} />
            <span className="toggle-switch" />
            <span>Generate grounded answer</span>
          </label>
        </form>
        {!status?.available && <p className="form-hint">Passage search works without a model key. Set a provider key in the local environment to enable generated answers.</p>}
      </Panel>
      {loading && <LoadingState label="Searching the indexed report passages" />}
      {error && <ErrorState message={error} />}
      {result && (
        <div className="results-stack">
          {result.answer && (
            <Panel title="Grounded answer" subtitle={result.generation_status === 'unavailable' ? 'Answer generation was unavailable; retrieved passages are shown below.' : 'Generated from the retrieved evidence.'} className="answer-panel">
              <div className="answer-text">{result.answer}</div>
              {result.generation_metrics && <div className="metric-footnote"><Clock3 size={13} /> {result.generation_metrics.latency_ms ?? '—'} ms · {result.generation_metrics.total_tokens ?? '—'} tokens</div>}
            </Panel>
          )}
          <Panel title="Retrieved passages" subtitle={`${result.chunks.length} matching passage${result.chunks.length === 1 ? '' : 's'} from the persisted index`}>
            {result.chunks.length ? (
              <div className="passage-list">
                {result.chunks.map((chunk, index) => (
                  <article className="passage-card" key={`${chunk.source}-${chunk.page}-${index}`}>
                    <div className="passage-heading">
                      <div className="passage-icon"><BookOpenText size={15} /></div>
                      <div><strong>{chunk.source}</strong><span>Page {chunk.page}</span></div>
                      {typeof chunk.similarity === 'number' && <span className="relevance-score">{chunk.similarity.toFixed(3)} match</span>}
                    </div>
                    <p>{chunk.text}</p>
                  </article>
                ))}
              </div>
            ) : <EmptyState title="No relevant passages" description="The current retrieval threshold returned no evidence for this question." />}
          </Panel>
        </div>
      )}
    </>
  )
}

export function SqlPage() {
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<SqlResult | null>(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!question.trim()) {
      setError('Enter a financial question to query the ledger.')
      return
    }
    setPending(true)
    setResult(null)
    setError(null)
    try {
      setResult(await querySql(question.trim()))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The SQL analysis request could not be completed.')
    } finally {
      setPending(false)
    }
  }

  return (
    <>
      <PageHeader eyebrow="STRUCTURED DATA · GUARDED SQL" title="SQL analysis" description="Ask natural-language questions of the local financial ledger. SQL is generated, validated and executed by the Python backend." />
      <div className="safety-strip"><ShieldCheck size={17} /><span><strong>Read-only by design.</strong> The frontend cannot execute SQL directly; the backend validates a single SELECT before execution.</span></div>
      <Panel title="Ask the ledger" subtitle="Try “Show the top 5 vendors by payment amount.”">
        <form className="sql-form" onSubmit={(event) => void submit(event)}>
          <div className="search-input-wrap"><Database size={17} /><input value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a question about transactions, vendors or payments…" aria-label="Financial question" /></div>
          <button className="button button-primary" disabled={pending}>{pending ? <RefreshCw size={15} className="spin" /> : <Play size={15} />} Generate and run</button>
        </form>
      </Panel>
      {pending && <LoadingState label="Generating, validating and executing a read-only query" />}
      {error && <ErrorState message={error} />}
      {result && (
        <div className="results-stack">
          <div className="sql-status-grid">
            <div className="sql-status-card"><span>Validation</span><strong className={`status-word status-${result.validation_status}`}>{result.validation_status ?? 'not run'}</strong></div>
            <div className="sql-status-card"><span>Execution</span><strong className={`status-word status-${result.execution_status}`}>{result.execution_status ?? 'not run'}</strong></div>
            <div className="sql-status-card"><span>Returned records</span><strong>{formatInteger(result.result_count)}</strong></div>
          </div>
          <Panel title="Generated query" subtitle={result.explanation || 'Query generated by the existing Text-to-SQL service.'}>
            {result.generated_sql ? <pre className="sql-code">{result.generated_sql}</pre> : <EmptyState title="No SQL was generated" description={result.error_message ?? 'The pipeline did not return a SQL statement.'} />}
            {result.error_message && <div className="inline-warning"><AlertTriangle size={15} />{result.error_message}</div>}
            {result.generation_metrics && <div className="metric-footnote"><Clock3 size={13} /> {result.generation_metrics.latency_ms ?? '—'} ms · {result.generation_metrics.total_tokens ?? '—'} tokens</div>}
          </Panel>
          <Panel title="Query results" subtitle={`${formatInteger(result.result_count)} row${result.result_count === 1 ? '' : 's'} returned by the backend`}>
            {result.result_rows?.length ? <DataTable rows={result.result_rows} /> : <EmptyState title="No matching rows" description={result.execution_status === 'succeeded' ? 'The validated query completed successfully and returned no records.' : 'Results are unavailable until a query completes successfully.'} />}
            {result.truncated && <div className="form-hint">The backend row limit was reached; displayed results may be truncated.</div>}
          </Panel>
        </div>
      )}
    </>
  )
}

export function AnomaliesPage() {
  const { data: vendorOptions, error: vendorLoadError } = useLoad<Vendor[]>(getVendors)
  const [flaggedOnly, setFlaggedOnly] = useState(false)
  const [vendorId, setVendorId] = useState('')
  const [rangeMin, setRangeMin] = useState('')
  const [rangeMax, setRangeMax] = useState('')
  const [page, setPage] = useState(0)
  const [selected, setSelected] = useState<AnomalyRecord | null>(null)
  const [caseBusy, setCaseBusy] = useState(false)
  const [caseError, setCaseError] = useState<string | null>(null)
  const [caseNotice, setCaseNotice] = useState<string | null>(null)
  const [query, setQuery] = useState({
    flaggedOnly: false,
    vendorId: '',
    minimumAmount: undefined as number | undefined,
    maximumAmount: undefined as number | undefined,
    page: 0,
  })
  const loadAnomalies = useCallback(
    () => getAnomalies({
      limit: 25,
      offset: query.page * 25,
      flaggedOnly: query.flaggedOnly,
      vendorId: query.vendorId || undefined,
      minimumAmount: query.minimumAmount,
      maximumAmount: query.maximumAmount,
    }),
    [query],
  )
  const { data, loading, error, setError } = useLoad<AnomalyResponse>(loadAnomalies)
  function applyFilters(event: FormEvent) {
    event.preventDefault()
    const minimumAmount = rangeMin ? Number(rangeMin) : undefined
    const maximumAmount = rangeMax ? Number(rangeMax) : undefined
    if ((minimumAmount !== undefined && !Number.isFinite(minimumAmount)) ||
        (maximumAmount !== undefined && !Number.isFinite(maximumAmount)) ||
        (minimumAmount !== undefined && maximumAmount !== undefined && minimumAmount > maximumAmount)) {
      setError('Enter a valid amount range where the minimum does not exceed the maximum.')
      return
    }
    setError(null)
    setPage(0)
    setSelected(null)
    setQuery({ flaggedOnly, vendorId, minimumAmount, maximumAmount, page: 0 })
  }

  async function createReviewCase() {
    if (!selected?.predicted_anomaly || caseBusy) return
    setCaseBusy(true)
    setCaseError(null)
    setCaseNotice(null)
    try {
      const result = await createCase(selected.transaction_id)
      setCaseNotice(result.created
        ? 'Review case created.'
        : 'A review case already exists for this transaction.')
    } catch (cause) {
      setCaseError(cause instanceof Error ? cause.message : 'The review case could not be created.')
    } finally {
      setCaseBusy(false)
    }
  }

  return (
    <>
      <PageHeader eyebrow="MODEL OUTPUT · REVIEW REQUIRED" title="Anomaly detection" description="Explore saved Isolation Forest scores and inspect potential anomalies. A flag is a model signal—not confirmed fraud." />
      <div className="caveat-strip"><AlertTriangle size={17} /><span>Predictions are loaded from saved output. This page does not retrain the model, and anomaly scores are not probabilities.</span></div>
      <div className="metric-grid three-metrics">
        <MetricCard label="Transactions scored" value={formatInteger(data?.total)} note={`Model ${String(data?.metadata.model_version ?? 'unavailable')}`} icon={<Database size={18} />} />
        <MetricCard label="Potential anomalies" value={formatInteger(data?.flagged)} note={data?.total ? `${((data.flagged / data.total) * 100).toFixed(2)}% of scored rows` : 'No saved outputs'} icon={<AlertTriangle size={18} />} tone="amber" />
        <MetricCard label="Current view" value={formatInteger(data?.filtered)} note={query.flaggedOnly ? 'Potential anomalies only' : 'All matching transactions'} icon={<Filter size={18} />} tone="teal" />
      </div>
      <Panel title="Filter saved predictions" subtitle="Filters are applied to the saved prediction file on the local API.">
        <form className="filter-form" onSubmit={applyFilters}>
          <label className="filter-field"><span>Vendor</span>
            <select value={vendorId} onChange={(event) => setVendorId(event.target.value)}>
              <option value="">All vendors</option>
              {(vendorOptions ?? []).map((item) => <option value={item.vendor_id} key={item.vendor_id}>{item.vendor_name} · {item.vendor_id}</option>)}
            </select>
          </label>
          <label className="filter-field"><span>Minimum amount</span><input type="number" min="0" step="any" value={rangeMin} onChange={(event) => setRangeMin(event.target.value)} placeholder="Any" /></label>
          <label className="filter-field"><span>Maximum amount</span><input type="number" min="0" step="any" value={rangeMax} onChange={(event) => setRangeMax(event.target.value)} placeholder="Any" /></label>
          <label className="toggle-row anomaly-toggle"><input type="checkbox" checked={flaggedOnly} onChange={(event) => setFlaggedOnly(event.target.checked)} /><span className="toggle-switch" /><span>Potential anomalies only</span></label>
          <button className="button button-secondary" disabled={loading}><Filter size={15} /> Apply filters</button>
        </form>
      </Panel>
      {loading && <LoadingState label="Loading saved anomaly predictions" />}
      {error && <ErrorState message={error} />}
      {vendorLoadError && <ErrorState message={`Vendor filter options could not be loaded: ${vendorLoadError}`} />}
      {!loading && data && !data.available && <EmptyState title="No saved predictions" description="Generate anomaly predictions with the existing pipeline, then refresh this workspace." icon={<AlertTriangle size={20} />} />}
      {data?.available && (
        <>
          <div className="content-grid anomaly-grid">
            <Suspense fallback={<LoadingState label="Loading anomaly chart" />}>
              <DataVisualizations type="anomalies" records={data.items} />
            </Suspense>
            <Panel title="Model context" subtitle="Saved artifact metadata">
              <div className="metadata-list">
                {Object.entries(data.metadata).filter(([key]) => key !== 'feature_columns').slice(0, 8).map(([key, value]) => (
                  <div key={key}><span>{key.replace(/_/g, ' ')}</span><strong>{formatValue(value)}</strong></div>
                ))}
                {!Object.keys(data.metadata).length && <span className="muted-copy">No model metadata found.</span>}
              </div>
            </Panel>
          </div>
          <Panel title="Transaction records" subtitle={`${formatInteger(data.filtered)} records match the current filters`} action={
            <div className="pagination">
              <button className="button button-quiet" onClick={() => { const next = Math.max(0, page - 1); setPage(next); setQuery((value) => ({ ...value, page: next })) }} disabled={page === 0 || loading}>Previous</button>
              <span>Page {page + 1}</span>
              <button className="button button-quiet" onClick={() => { const next = page + 1; setPage(next); setQuery((value) => ({ ...value, page: next })) }} disabled={(page + 1) * 25 >= data.filtered || loading}>Next</button>
            </div>
          }>
            <DataTable
              rows={data.items}
              columns={['transaction_id', 'vendor_id', 'transaction_date', 'transaction_type', 'amount', 'currency', 'predicted_anomaly', 'anomaly_score']}
              rowKey="transaction_id"
              onRowClick={setSelected}
              compact
            />
            {selected && (
              <div className="selected-detail">
                <div><div><span className={`signal-pill ${selected.predicted_anomaly ? 'signal-warning' : 'signal-neutral'}`}>{selected.predicted_anomaly ? 'Potential anomaly' : 'Not flagged'}</span></div><strong>{selected.transaction_id}</strong><span>{selected.vendor_id} · {formatAmount(selected.amount, selected.currency)}</span></div>
                <div><span>Anomaly score</span><strong>{Number.isFinite(selected.anomaly_score) ? selected.anomaly_score.toFixed(5) : '—'}</strong></div>
                {selected.explanation && <p>{selected.explanation}</p>}
                <div className="selected-evidence">
                  <strong>Observed feature evidence</strong>
                  <span>These saved inputs provide context, not causal feature attribution.</span>
                  <DataTable rows={anomalyEvidenceRows(selected)} columns={['field', 'value']} compact />
                </div>
                {selected.predicted_anomaly && (
                  <div className="case-create-row">
                    <button className="button button-secondary" onClick={() => void createReviewCase()} disabled={caseBusy}>
                      <ClipboardList size={15} />{caseBusy ? 'Creating case…' : 'Create review case'}
                    </button>
                    {caseNotice && <span role="status">{caseNotice} <Link to="/cases">Open case review</Link></span>}
                    {caseError && <span className="case-inline-error" role="alert">{caseError}</span>}
                  </div>
                )}
              </div>
            )}
          </Panel>
        </>
      )}
    </>
  )
}

const caseStatuses: CaseStatus[] = ['new', 'under_review', 'escalated', 'resolved', 'dismissed']

export function CasesPage() {
  const [cases, setCases] = useState<InvestigationCase[]>([])
  const [caseMetrics, setCaseMetrics] = useState<CaseWorkflowMetrics | null>(null)
  const [apImports, setApImports] = useState<APPaymentImport[]>([])
  const [apData, setApData] = useState<APPaymentDuplicates | null>(null)
  const [apAnomalyScreen, setApAnomalyScreen] = useState<APAnomalyScreen | null>(null)
  const [selectedCaseId, setSelectedCaseId] = useState('')
  const [selectedCase, setSelectedCase] = useState<InvestigationCase | null>(null)
  const [caseDetailAttempt, setCaseDetailAttempt] = useState(0)
  const [selectedDuplicateId, setSelectedDuplicateId] = useState('')
  const [selectedApAnomalyId, setSelectedApAnomalyId] = useState('')
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadInputVersion, setUploadInputVersion] = useState(0)
  const [documentFile, setDocumentFile] = useState<File | null>(null)
  const [documentInputVersion, setDocumentInputVersion] = useState(0)
  const [statusFilter, setStatusFilter] = useState<CaseStatus | ''>('')
  const [draftStatus, setDraftStatus] = useState<CaseStatus>('new')
  const [draftActionability, setDraftActionability] = useState<CaseActionability | ''>('')
  const [draftFindingVerdict, setDraftFindingVerdict] = useState<DuplicateFindingVerdict | ''>('')
  const [assignee, setAssignee] = useState('')
  const [comment, setComment] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [listLoading, setListLoading] = useState(true)
  const [detailLoading, setDetailLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [importing, setImporting] = useState(false)
  const [creatingDuplicateCase, setCreatingDuplicateCase] = useState(false)
  const [creatingApAnomalyCase, setCreatingApAnomalyCase] = useState(false)
  const [uploadingDocument, setUploadingDocument] = useState(false)
  const [deletingDocumentId, setDeletingDocumentId] = useState('')
  const [investigating, setInvestigating] = useState(false)
  const [investigationQuestion, setInvestigationQuestion] = useState(
    'Has this vendor or invoice been paid before? Show relevant payment records and explain what the reviewer should verify.',
  )
  const [allowCloudAnalysis, setAllowCloudAnalysis] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [apError, setApError] = useState<string | null>(null)
  const [apNotice, setApNotice] = useState<string | null>(null)
  const [apRefresh, setApRefresh] = useState(0)

  useEffect(() => {
    let active = true
    getCases(statusFilter || undefined)
      .then(({ cases: loadedCases }) => {
        if (!active) return
        setCases(loadedCases)
        const nextCaseId = loadedCases[0]?.case_id ?? ''
        setSelectedCase(null)
        setDetailLoading(Boolean(nextCaseId))
        setSelectedCaseId(nextCaseId)
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Cases could not be loaded.')
      })
      .finally(() => {
        if (active) setListLoading(false)
      })
    return () => { active = false }
  }, [statusFilter, refresh])

  useEffect(() => {
    let active = true
    getCaseMetrics()
      .then((metrics) => { if (active) setCaseMetrics(metrics) })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Workflow metrics could not be loaded.')
      })
    return () => { active = false }
  }, [refresh])

  useEffect(() => {
    let active = true
    Promise.all([getApPaymentImports(), getDuplicatePaymentCandidates()])
      .then(async ([importsResult, duplicateResult]) => {
        if (!active) return
        setApImports(importsResult.imports)
        setApData(duplicateResult)
        const latestBatchId = duplicateResult.latest_import?.batch_id
        if (!latestBatchId) {
          setApAnomalyScreen(null)
          return
        }
        try {
          const screen = await getApAnomalyScreen(latestBatchId)
          if (!active) return
          setApAnomalyScreen(screen)
          setSelectedApAnomalyId(screen.findings[0]?.payment_id ?? '')
        } catch (cause) {
          if (active) setApError(cause instanceof Error
            ? cause.message
            : 'AP anomaly screening could not be loaded.')
        }
      })
      .catch((cause: unknown) => {
        if (active) setApError(cause instanceof Error ? cause.message : 'AP payment data could not be loaded.')
      })
    return () => { active = false }
  }, [apRefresh])

  useEffect(() => {
    if (!selectedCaseId) return
    let active = true
    getCase(selectedCaseId)
      .then((loadedCase) => {
        if (!active) return
        setSelectedCase(loadedCase)
        setDraftStatus(loadedCase.status)
        setDraftActionability(loadedCase.actionability ?? '')
        setDraftFindingVerdict(loadedCase.finding_verdict ?? '')
        setAssignee(loadedCase.assigned_to ?? '')
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Case details could not be loaded.')
      })
      .finally(() => {
        if (active) setDetailLoading(false)
      })
    return () => { active = false }
  }, [selectedCaseId, refresh, caseDetailAttempt])

  async function reloadSelectedCase(caseId: string) {
    const refreshedCase = await getCase(caseId)
    setSelectedCase(refreshedCase)
    setDraftStatus(refreshedCase.status)
    setDraftActionability(refreshedCase.actionability ?? '')
    setDraftFindingVerdict(refreshedCase.finding_verdict ?? '')
    setAssignee(refreshedCase.assigned_to ?? '')
  }

  async function uploadApSnapshot(event: FormEvent) {
    event.preventDefault()
    if (!uploadFile || importing) return
    if (uploadFile.size > 2_000_000) {
      setApError('CSV content must be at most 2 MB.')
      return
    }
    if (!uploadFile.name.toLowerCase().endsWith('.csv')) {
      setApError('Choose a CSV file with a .csv filename.')
      return
    }
    setImporting(true)
    setApError(null)
    setApNotice(null)
    try {
      const { import: result } = await importApPayments(uploadFile.name, await uploadFile.text())
      setApNotice(result.created
        ? `Imported ${result.row_count} payments from ${result.filename}; found ${result.duplicate_group_count ?? 0} possible duplicate group(s).`
        : `${result.filename} was already imported; the existing snapshot was kept.`)
      setUploadFile(null)
      setUploadInputVersion((value) => value + 1)
      setApRefresh((value) => value + 1)
    } catch (cause) {
      setApError(cause instanceof Error ? cause.message : 'The AP payment CSV could not be imported.')
    } finally {
      setImporting(false)
    }
  }

  async function createDuplicateReviewCase(group: DuplicatePaymentGroup) {
    if (creatingDuplicateCase) return
    setCreatingDuplicateCase(true)
    setError(null)
    setNotice(null)
    try {
      const result = await createDuplicatePaymentCase(group.batch_id, group.duplicate_id)
      setNotice(result.created
        ? 'Duplicate-payment candidate added to the investigation queue.'
        : 'A case for this duplicate-payment candidate is already in the queue.')
      setListLoading(true)
      setDetailLoading(true)
      setRefresh((value) => value + 1)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The duplicate-payment case could not be created.')
    } finally {
      setCreatingDuplicateCase(false)
    }
  }

  async function createApAnomalyReviewCase() {
    const batchId = apData?.latest_import?.batch_id
    const finding = apAnomalyScreen?.findings.find(
      (item) => item.payment_id === selectedApAnomalyId,
    )
    if (!batchId || !finding || creatingApAnomalyCase) return
    setCreatingApAnomalyCase(true)
    setError(null)
    setNotice(null)
    try {
      const result = await createApAnomalyCase(batchId, finding.payment_id)
      setNotice(result.created
        ? 'AP anomaly signal added to the human review queue.'
        : 'A case for this AP payment signal is already in the queue.')
      setListLoading(true)
      setDetailLoading(true)
      setRefresh((value) => value + 1)
    } catch (cause) {
      setError(cause instanceof Error
        ? cause.message
        : 'The AP anomaly review case could not be created.')
    } finally {
      setCreatingApAnomalyCase(false)
    }
  }

  async function uploadCasePdf(event: FormEvent) {
    event.preventDefault()
    if (!selectedCase || !documentFile || uploadingDocument) return
    if (documentFile.size > 5_000_000) {
      setError('PDF must be at most 5 MB.')
      return
    }
    if (!documentFile.name.toLowerCase().endsWith('.pdf')) {
      setError('Choose a PDF file with a .pdf filename.')
      return
    }
    setUploadingDocument(true)
    setError(null)
    setNotice(null)
    try {
      const result = await uploadCaseDocument(selectedCase.case_id, documentFile)
      await reloadSelectedCase(selectedCase.case_id)
      setDocumentFile(null)
      setDocumentInputVersion((value) => value + 1)
      setNotice(result.created
        ? `Extracted local text from ${result.document.filename}.`
        : `${result.document.filename} was already attached to this case.`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The case PDF could not be added.')
    } finally {
      setUploadingDocument(false)
    }
  }

  async function removeCasePdf(documentId: string) {
    if (!selectedCase || deletingDocumentId) return
    setDeletingDocumentId(documentId)
    setError(null)
    try {
      await deleteCaseDocument(selectedCase.case_id, documentId)
      await reloadSelectedCase(selectedCase.case_id)
      setNotice('The PDF text was removed from this case and recorded in its history.')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The case PDF could not be removed.')
    } finally {
      setDeletingDocumentId('')
    }
  }

  async function runCaseInvestigation() {
    if (!selectedCase || investigating) return
    setInvestigating(true)
    setError(null)
    setNotice(null)
    try {
      await investigateCase(
        selectedCase.case_id,
        investigationQuestion,
        allowCloudAnalysis,
      )
      await reloadSelectedCase(selectedCase.case_id)
      setNotice('AP case investigation completed and saved to the case history.')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The case investigation could not be completed.')
    } finally {
      setInvestigating(false)
    }
  }

  async function saveCase(event: FormEvent) {
    event.preventDefault()
    if (!selectedCase || saving) return
    const updates: CaseUpdate = {}
    if (draftStatus !== selectedCase.status) updates.status = draftStatus
    if (draftActionability !== (selectedCase.actionability ?? '')) {
      updates.actionability = draftActionability || null
    }
    if (draftFindingVerdict !== (selectedCase.finding_verdict ?? '')) {
      updates.finding_verdict = draftFindingVerdict || null
    }
    const normalizedAssignee = assignee.trim() || null
    if (normalizedAssignee !== selectedCase.assigned_to) updates.assigned_to = normalizedAssignee
    if (comment.trim()) updates.comment = comment.trim()
    if (!Object.keys(updates).length) {
      setNotice('There are no changes to save.')
      return
    }

    setSaving(true)
    setError(null)
    setNotice(null)
    try {
      await updateCase(selectedCase.case_id, updates)
      setComment('')
      setNotice('Case update saved to its history.')
      setListLoading(true)
      setDetailLoading(true)
      setRefresh((value) => value + 1)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The case update could not be saved.')
    } finally {
      setSaving(false)
    }
  }

  const rows = cases.map((item) => ({
    case_id: item.case_id,
    source_type: item.source_type.replace(/_/g, ' '),
    source_key: item.source_key,
    vendor_id: String(item.evidence.vendor_id ?? '—'),
    status: item.status.replace(/_/g, ' '),
    actionability: item.actionability?.replace(/_/g, ' ') ?? 'not rated',
    assigned_to: item.assigned_to ?? 'Unassigned',
    updated_at: item.updated_at,
  }))
  const evidenceRows = selectedCase
    ? Object.entries(selectedCase.evidence).map(([field, value]) => ({ field, value }))
    : []
  const duplicateGroups = apData?.duplicate_groups ?? []
  const selectedDuplicate = duplicateGroups.find(
    (group) => group.duplicate_id === selectedDuplicateId,
  ) ?? duplicateGroups[0] ?? null
  const duplicateRows = duplicateGroups.map((group) => ({
    duplicate_id: group.duplicate_id,
    vendor_id: group.vendor_id,
    invoice_number: group.invoice_number,
    invoice_date: group.invoice_date,
    amount: `${group.amount} ${group.currency}`,
    payment_count: group.payment_count,
  }))
  const apAnomalyRows = (apAnomalyScreen?.findings ?? []).map((finding) => ({
    payment_id: finding.payment_id,
    vendor_id: finding.vendor_id,
    invoice_number: finding.invoice_number,
    amount: `${finding.amount.toLocaleString()} ${finding.currency}`,
    anomaly_score: finding.anomaly_score.toFixed(4),
  }))
  const selectedApAnomaly = apAnomalyScreen?.findings.find(
    (finding) => finding.payment_id === selectedApAnomalyId,
  ) ?? apAnomalyScreen?.findings[0] ?? null
  const latestReport = selectedCase?.latest_investigation?.report
  const investigationFindingRows = (latestReport?.findings ?? []).map((finding, index) => ({
    id: index,
    kind: String(finding.kind ?? 'evidence'),
    statement: String(finding.statement ?? JSON.stringify(finding)),
    references: String(finding.payment_ids ?? ''),
  }))
  const anomalyFindingRows = (latestReport?.anomaly_analysis?.findings ?? []).map((finding) => ({
    payment: String(finding.payment_id ?? '—'),
    vendor: String(finding.vendor_id ?? '—'),
    amount: `${String(finding.amount ?? '—')} ${String(finding.currency ?? '')}`.trim(),
    score: String(finding.anomaly_score ?? '—'),
  }))
  const sqlResultRows = (latestReport?.sql_result?.result_rows ?? []).map((row, index) => ({
    row: index + 1,
    result: Object.entries(row).map(([key, value]) => `${key}: ${String(value)}`).join(' · '),
  }))
  const investigationAgentRows = Object.entries(
    latestReport?.execution_trace.agent_status ?? {},
  ).map(([agent, status]) => ({
    agent,
    status,
    duration_ms: latestReport?.execution_trace.agent_durations_ms[agent] ?? '—',
  }))

  return (
    <>
      <PageHeader
        eyebrow="ACCOUNTS PAYABLE · HUMAN REVIEW"
        title="Case review"
        description="Investigate a possible vendor-payment exception: check the records, gather invoice or policy evidence, and record a human decision."
      />
      <div className="caveat-strip"><ShieldCheck size={17} /><span>Workflow: upload an AP snapshot → check exact duplicates and unusual-payment signals → retrieve evidence → review → record a human decision. Case data stays local unless you explicitly enable cloud SQL/LLM analysis. This prototype has no user accounts or access-control roles.</span></div>
      <Panel
        title="Review outcome metrics"
        subtitle="Calculated from reviewer labels and case history; unknown outcomes are not counted as positive."
      >
        <div className="metric-grid">
          <MetricCard
            label="Cases closed"
            value={`${formatInteger(caseMetrics?.closed_cases)} / ${formatInteger(caseMetrics?.total_cases)}`}
            note={caseMetrics?.closure_rate == null ? 'No cases yet' : `${caseMetrics.closure_rate}% closed`}
            icon={<ClipboardList size={18} />}
          />
          <MetricCard
            label="Actionable alerts"
            value={caseMetrics?.actionability.actionable_rate == null
              ? 'Not rated'
              : `${caseMetrics.actionability.actionable_rate}%`}
            note={`${formatInteger(caseMetrics?.actionability.decisive_ratings)} decisive ratings; excludes “needs more info”`}
            icon={<Gauge size={18} />}
            tone="teal"
          />
          <MetricCard
            label="Reviewed-candidate precision"
            value={caseMetrics?.duplicate_review.precision_among_reviewed_candidates == null
              ? 'Not measured'
              : `${caseMetrics.duplicate_review.precision_among_reviewed_candidates}%`}
            note={`${formatInteger(caseMetrics?.duplicate_review.reviewed_candidates)} candidate verdicts; recall unavailable`}
            icon={<ShieldCheck size={18} />}
            tone="violet"
          />
          <MetricCard
            label="Average resolution time"
            value={caseMetrics?.resolution_time.average_hours == null
              ? 'Not measured'
              : `${caseMetrics.resolution_time.average_hours} h`}
            note={`${formatInteger(caseMetrics?.resolution_time.sample_count)} closed cases with timing data`}
            icon={<Clock3 size={18} />}
            tone="amber"
          />
        </div>
        <p className="form-hint">
          Duplicate recall needs review labels from payments that were not flagged. Time saved is not estimated until a manual reporting baseline is recorded.
        </p>
      </Panel>
      {error && <ErrorState message={error} />}
      {notice && <div className="case-notice" role="status">{notice}</div>}
      <Panel
        title="AP payment snapshot"
        subtitle="Upload a complete CSV snapshot to check for repeated paid invoices; source financial data is not changed."
        action={
          <div className="case-sample-links">
            <a className="text-link" href="/samples/ap_payment_snapshot.csv" download>Download 10,000-row AP CSV</a>
            <a className="text-link" href="/samples/ap_payment_review_policy_demo.pdf" download>Download synthetic AP policy PDF</a>
          </div>
        }
      >
        <form className="ap-import-form" onSubmit={(event) => void uploadApSnapshot(event)}>
          <label className="filter-field">
            <span>Payment CSV (up to 2 MB; maximum 10,000 rows)</span>
            <input
              key={uploadInputVersion}
              type="file"
              accept=".csv,text/csv"
              onChange={(event) => setUploadFile(event.target.files?.[0] ?? null)}
            />
          </label>
          <button className="button button-primary" type="submit" disabled={!uploadFile || importing}>
            <Upload size={15} />{importing ? 'Importing and checking…' : 'Import and check'}
          </button>
          <p className="form-hint">
            CSV headers: payment_id, vendor_id, invoice_number, invoice_date, payment_date,
            amount, currency, payment_status. Dates use YYYY-MM-DD. Each upload is an
            independent full snapshot, and exact file re-uploads are idempotent.
          </p>
          <p className="form-hint">
            The 10,000-row fixture is synthetic and includes exact-repeat and near-match examples,
            plus injected unusual amounts for exploratory anomaly screening. Duplicate checks run on import;
            the local AP anomaly screen runs against that same snapshot. It does not update the separate financial ledger.
          </p>
        </form>
        {apError && <div className="case-inline-error ap-error" role="alert">{apError}</div>}
        {apNotice && <div className="case-notice" role="status">{apNotice}</div>}
        {apImports.length > 0 && (
          <div className="ap-import-history">
            <strong><FileSpreadsheet size={15} /> Recent imports</strong>
            {apImports.slice(0, 3).map((item) => (
              <span key={item.batch_id}>
                {item.filename} · {item.row_count} rows · {new Date(item.imported_at).toLocaleString()}
              </span>
            ))}
          </div>
        )}
      </Panel>

      <Panel
        title="Possible duplicate payments"
        subtitle={apData?.latest_import
          ? `Exact matches in ${apData.latest_import.filename}; candidates require human review.`
          : 'Import a complete AP payment snapshot to begin checking for repeat payments.'}
      >
        {apData?.duplicate_groups.length ? (
          <>
            <DataTable
              rows={duplicateRows}
              columns={['vendor_id', 'invoice_number', 'invoice_date', 'amount', 'payment_count']}
              rowKey="duplicate_id"
              onRowClick={(row) => setSelectedDuplicateId(String(row.duplicate_id))}
              compact
            />
            {selectedDuplicate && (
              <div className="ap-duplicate-detail">
                <div>
                  <strong>Review candidate · {selectedDuplicate.invoice_number}</strong>
                  <span>{selectedDuplicate.interpretation}</span>
                  <span>Payments: {selectedDuplicate.payments.map((payment) => payment.payment_id).join(', ')}</span>
                  <span>Possible repeated amount: {selectedDuplicate.possible_duplicate_amount} {selectedDuplicate.currency}</span>
                  <span>
                    Vendor snapshot: {selectedDuplicate.vendor_history.record_count} records;
                    paid totals by currency {Object.entries(selectedDuplicate.vendor_history.paid_amount_by_currency)
                      .map(([currency, amount]) => `${amount} ${currency}`).join(', ') || 'none'}.
                  </span>
                  <span>
                    {selectedDuplicate.same_invoice_records.length} related same-invoice record(s)
                    {selectedDuplicate.same_invoice_records_truncated ? ' shown (list capped at 20)' : ''}.
                  </span>
                </div>
                <button
                  className="button button-secondary"
                  type="button"
                  onClick={() => void createDuplicateReviewCase(selectedDuplicate)}
                  disabled={creatingDuplicateCase}
                >
                  <ClipboardList size={15} />
                  {creatingDuplicateCase ? 'Creating case…' : 'Create review case'}
                </button>
              </div>
            )}
          </>
        ) : (
          <EmptyState
            title={apData?.latest_import ? 'No exact duplicate candidates' : 'No AP snapshot imported'}
            description={apData?.latest_import
              ? 'No invoice key matched across multiple PAID rows in the most recent snapshot.'
              : 'Use the upload panel above or download the seeded synthetic AP sample to try the workflow.'}
            icon={<FileSpreadsheet size={20} />}
          />
        )}
      </Panel>

      <Panel
        title="Unusual AP payment signals"
        subtitle={apAnomalyScreen?.status === 'scored'
          ? `Isolation Forest flagged ${apAnomalyScreen.flagged_count} of ${apAnomalyScreen.row_count} rows in the latest snapshot. These are review signals, not fraud findings.`
          : apAnomalyScreen?.status === 'insufficient_data'
            ? `The latest snapshot has ${apAnomalyScreen.row_count} rows; at least 20 are required for exploratory anomaly scoring.`
            : 'Import an AP snapshot to run the local anomaly screen.'}
      >
        {apAnomalyScreen?.status === 'scored' && apAnomalyScreen.findings.length > 0 ? (
          <>
            <DataTable
              rows={apAnomalyRows}
              columns={['payment_id', 'vendor_id', 'invoice_number', 'amount', 'anomaly_score']}
              rowKey="payment_id"
              onRowClick={(row) => setSelectedApAnomalyId(String(row.payment_id))}
              compact
            />
            {selectedApAnomaly && (
              <div className="ap-duplicate-detail">
                <div>
                  <strong>Model signal · {selectedApAnomaly.payment_id}</strong>
                  <span>{selectedApAnomaly.explanation}</span>
                  <span>
                    Vendor baseline: {selectedApAnomaly.vendor_history_payment_count} payments;
                    median amount {selectedApAnomaly.vendor_history_median_amount.toLocaleString()} {selectedApAnomaly.currency}.
                  </span>
                  <span>{apAnomalyScreen.caveat}</span>
                </div>
                <button
                  className="button button-secondary"
                  type="button"
                  onClick={() => void createApAnomalyReviewCase()}
                  disabled={creatingApAnomalyCase}
                >
                  <ClipboardList size={15} />
                  {creatingApAnomalyCase ? 'Creating case…' : 'Create review case'}
                </button>
              </div>
            )}
          </>
        ) : (
          <EmptyState
            title={apAnomalyScreen?.status === 'insufficient_data'
              ? 'Not enough AP history to score'
              : apData?.latest_import
                ? 'No model signals available'
                : 'No AP snapshot imported'}
            description={apAnomalyScreen?.status === 'scored'
              ? 'No payments were flagged by this exploratory batch model.'
              : apAnomalyScreen?.caveat ?? 'Import the 10,000-row synthetic AP sample to see review signals.'}
            icon={<Gauge size={20} />}
          />
        )}
      </Panel>

      <Panel
        title="Investigation queue"
        subtitle={`${cases.length} case${cases.length === 1 ? '' : 's'} in this local review store`}
        action={
          <label className="select-compact">
            <span className="sr-only">Filter cases by status</span>
            <select value={statusFilter} onChange={(event) => {
              setListLoading(true)
              setError(null)
              setStatusFilter(event.target.value as CaseStatus | '')
            }}>
              <option value="">All statuses</option>
              {caseStatuses.map((status) => <option value={status} key={status}>{status.replace(/_/g, ' ')}</option>)}
            </select>
          </label>
        }
      >
        {listLoading ? <LoadingState label="Loading review cases" /> : cases.length ? (
          <DataTable
            rows={rows}
            columns={['source_type', 'source_key', 'vendor_id', 'status', 'assigned_to', 'updated_at']}
            rowKey="case_id"
            onRowClick={(row) => {
              setDetailLoading(true)
              setSelectedCase(null)
              setSelectedCaseId(String(row.case_id))
              setCaseDetailAttempt((attempt) => attempt + 1)
              setError(null)
              setNotice(null)
            }}
            compact
          />
        ) : (
          <EmptyState
            title="No review cases yet"
            description="Import an AP snapshot and open an exact-duplicate or unusual-payment signal, or use the supporting ledger anomaly page."
            icon={<ClipboardList size={20} />}
          />
        )}
      </Panel>

      {selectedCaseId && (
        <div className="case-workspace">
          {detailLoading && <LoadingState label="Loading selected case" />}
          {selectedCase && (
            <>
              <div className="content-grid">
                <Panel
                  title={selectedCase.source_type === 'duplicate_payment'
                    ? `Duplicate candidate ${selectedCase.source_key}`
                    : `Payment ${String(selectedCase.evidence.payment_id ?? selectedCase.source_key)}`}
                  subtitle={selectedCase.source_type === 'duplicate_payment'
                    ? 'Saved payment records from the imported snapshot; this is a candidate, not a fraud conclusion.'
                    : selectedCase.evidence.import_batch_id
                      ? 'AP Isolation Forest screening signal from the uploaded snapshot; human review is required.'
                      : 'Saved evidence snapshot from the supporting ledger anomaly model'}
                >
                  <div className="case-evidence">
                    <DataTable rows={evidenceRows} columns={['field', 'value']} compact />
                  </div>
                </Panel>
                <Panel title="Review decision" subtitle="Record the reviewer’s disposition and any reason">
                  <form className="case-edit-form" onSubmit={(event) => void saveCase(event)}>
                    <label className="filter-field">
                      <span>Status</span>
                      <select value={draftStatus} onChange={(event) => setDraftStatus(event.target.value as CaseStatus)}>
                        {caseStatuses.map((status) => <option value={status} key={status}>{status.replace(/_/g, ' ')}</option>)}
                      </select>
                    </label>
                    <label className="filter-field">
                      <span>Was this alert actionable?</span>
                      <select
                        value={draftActionability}
                        onChange={(event) => setDraftActionability(event.target.value as CaseActionability | '')}
                      >
                        <option value="">Not rated</option>
                        <option value="actionable">Actionable</option>
                        <option value="not_actionable">Not actionable</option>
                        <option value="needs_more_info">Needs more information</option>
                      </select>
                    </label>
                    {selectedCase.source_type === 'duplicate_payment' && (
                      <label className="filter-field">
                        <span>Duplicate finding review</span>
                        <select
                          value={draftFindingVerdict}
                          onChange={(event) => setDraftFindingVerdict(event.target.value as DuplicateFindingVerdict | '')}
                        >
                          <option value="">Not reviewed</option>
                          <option value="confirmed_duplicate">Confirmed duplicate</option>
                          <option value="legitimate_payment">Legitimate payment</option>
                        </select>
                      </label>
                    )}
                    <label className="filter-field">
                      <span>Assigned reviewer</span>
                      <input value={assignee} onChange={(event) => setAssignee(event.target.value)} placeholder="Unassigned" maxLength={100} />
                    </label>
                    <label className="filter-field">
                      <span>Comment or decision reason</span>
                      <textarea value={comment} onChange={(event) => setComment(event.target.value)} maxLength={2000} rows={3} placeholder="Record what you reviewed or why you resolved/dismissed this case." />
                    </label>
                    <p className="form-hint">A comment is required when resolving or dismissing a case.</p>
                    <button className="button button-primary" disabled={saving}>
                      {saving ? 'Saving…' : 'Save review update'}
                    </button>
                  </form>
                </Panel>
              </div>
              <Panel
                title="Case documents"
                subtitle="Attach selectable-text invoices, vendor contracts, or payment policies. Extracted text and page references stay in the local case database; original PDF bytes are not retained."
              >
                <form className="case-document-form" onSubmit={(event) => void uploadCasePdf(event)}>
                  <label className="filter-field">
                    <span>PDF attachment (up to 5 MB and 100 pages)</span>
                    <input
                      key={documentInputVersion}
                      type="file"
                      accept=".pdf,application/pdf"
                      onChange={(event) => setDocumentFile(event.target.files?.[0] ?? null)}
                    />
                  </label>
                  <button className="button button-secondary" type="submit" disabled={!documentFile || uploadingDocument}>
                    <FileText size={15} />{uploadingDocument ? 'Extracting locally…' : 'Attach PDF'}
                  </button>
                  <p className="form-hint">Scanned PDFs need OCR first. PDF extraction is local. If you opt into cloud analysis below, only the retrieved excerpts and case evidence used for the summary are sent to the configured provider.</p>
                </form>
                {selectedCase.documents?.length ? (
                  <div className="case-document-list">
                    {selectedCase.documents.map((document) => (
                      <article className="case-document" key={document.document_id}>
                        <div>
                          <strong>{document.filename}</strong>
                          <span>{document.page_count} pages · {document.extracted_characters.toLocaleString()} extracted characters</span>
                        </div>
                        <button
                          className="button button-quiet"
                          type="button"
                          onClick={() => void removeCasePdf(document.document_id)}
                          disabled={Boolean(deletingDocumentId)}
                          aria-label={`Remove ${document.filename}`}
                        >
                          <Trash2 size={14} />{deletingDocumentId === document.document_id ? 'Removing…' : 'Remove'}
                        </button>
                      </article>
                    ))}
                  </div>
                ) : <EmptyState title="No case PDFs attached" description="Attach an invoice, contract, or policy so the investigation can retrieve relevant AP evidence with page citations." icon={<FileText size={19} />} />}
              </Panel>

              <Panel
                title="AP investigation"
                subtitle="LangGraph coordinates deterministic checks, local anomaly triage, AP-scoped SQL, case-document RAG, and an optional evidence-grounded LLM summary."
              >
                <form className="case-edit-form" onSubmit={(event) => {
                  event.preventDefault()
                  void runCaseInvestigation()
                }}>
                  <label className="filter-field">
                    <span>Question about this case</span>
                    <textarea
                      value={investigationQuestion}
                      onChange={(event) => setInvestigationQuestion(event.target.value)}
                      maxLength={1000}
                      rows={2}
                    />
                  </label>
                  <label className="case-cloud-consent">
                    <span>
                      <input
                        type="checkbox"
                        checked={allowCloudAnalysis}
                        onChange={(event) => setAllowCloudAnalysis(event.target.checked)}
                      />
                      Allow the configured cloud LLM to generate a read-only SQL query and summarize this case
                    </span>
                  </label>
                  <p className="form-hint">
                    Opting in sends your question to the provider for SQL generation and sends selected case facts,
                    query results, and retrieved PDF excerpts for summarization. SQL execution remains local,
                    read-only, and limited to this uploaded snapshot. Leave unchecked for local-only analysis.
                  </p>
                  <button className="button button-secondary" type="submit" disabled={investigating || !investigationQuestion.trim()}>
                    <Sparkles size={15} />{investigating ? 'Investigating…' : latestReport ? 'Run investigation again' : 'Investigate case'}
                  </button>
                </form>
                {investigating ? <LoadingState label="Running AP investigation graph" /> : latestReport ? (
                  <div className="case-investigation">
                    <p className="case-investigation-summary">{latestReport.summary}</p>
                    {latestReport.llm_summary && (
                      <p className="form-hint">
                        LLM synthesis: {latestReport.llm_summary.status}
                        {latestReport.llm_summary.status === 'not_requested'
                          ? ' · deterministic summary used'
                          : ''}
                      </p>
                    )}
                    {latestReport.warnings.map((warning) => (
                      <div className="info-strip" key={warning}><ShieldCheck size={15} /><span>{warning}</span></div>
                    ))}
                    {latestReport.llm_summary?.error && latestReport.llm_summary.status !== 'not_requested' && (
                      <div className="info-strip">
                        <ShieldCheck size={15} />
                        <span>LLM summary · {latestReport.llm_summary.status}: {latestReport.llm_summary.error}</span>
                      </div>
                    )}
                    {investigationFindingRows.length > 0 && (
                      <div className="case-investigation-section">
                        <strong>Structured record findings</strong>
                        <DataTable rows={investigationFindingRows} columns={['kind', 'statement', 'references']} compact />
                      </div>
                    )}
                    {latestReport.anomaly_analysis?.status === 'scored' && (
                      <div className="case-investigation-section">
                        <strong>
                          AP anomaly screen · {latestReport.anomaly_analysis.flagged_count} of{' '}
                          {latestReport.anomaly_analysis.row_count} rows flagged for review
                        </strong>
                        <p className="form-hint">{latestReport.anomaly_analysis.caveat}</p>
                        {anomalyFindingRows.length > 0 && (
                          <DataTable rows={anomalyFindingRows} columns={['payment', 'vendor', 'amount', 'score']} compact />
                        )}
                      </div>
                    )}
                    {latestReport.sql_result && (
                      <div className="case-investigation-section">
                        <strong>Natural-language SQL · {latestReport.sql_result.status ?? 'not run'}</strong>
                        {latestReport.sql_result.explanation && <p>{latestReport.sql_result.explanation}</p>}
                        {latestReport.sql_result.error_message && (
                          <div className="info-strip"><ShieldCheck size={15} /><span>{latestReport.sql_result.error_message}</span></div>
                        )}
                        {sqlResultRows.length > 0 && (
                          <DataTable rows={sqlResultRows} columns={['row', 'result']} compact />
                        )}
                        {latestReport.sql_result.generated_sql && (
                          <details className="case-agent-trace">
                            <summary>Generated SQL · {latestReport.sql_result.validation_status ?? 'not validated'}</summary>
                            <pre>{latestReport.sql_result.generated_sql}</pre>
                          </details>
                        )}
                        {latestReport.sql_result.scope_note && <p className="form-hint">{latestReport.sql_result.scope_note}</p>}
                      </div>
                    )}
                    {latestReport.document_passages.length > 0 && (
                      <div className="case-document-passages">
                        <strong>Retrieved AP evidence · semantic RAG</strong>
                        {latestReport.document_passages.map((passage, index) => (
                          <article className="case-document-passage" key={`${passage.source}-${passage.page}-${index}`}>
                            <strong>[{passage.source}, p. {passage.page}]</strong>
                            <p>{passage.excerpt}</p>
                            <span>Semantic similarity: {passage.similarity?.toFixed(3) ?? '—'} · Matched terms: {[...passage.matched_identifiers, ...passage.matched_topics].join(', ') || 'none'}</span>
                          </article>
                        ))}
                      </div>
                    )}
                    {latestReport.review_questions.length > 0 && (
                      <div className="case-review-questions">
                        <strong>Suggested human checks</strong>
                        <ul>{latestReport.review_questions.map((question) => <li key={question}>{question}</li>)}</ul>
                      </div>
                    )}
                    <details className="case-agent-trace">
                      <summary>Investigation agent trace · {new Date(selectedCase.latest_investigation?.created_at ?? '').toLocaleString()}</summary>
                      <DataTable rows={investigationAgentRows} columns={['agent', 'status', 'duration_ms']} compact />
                    </details>
                  </div>
                ) : (
                  <EmptyState
                    title="No investigation run yet"
                    description="Run the case graph to score the uploaded AP snapshot, query its records, retrieve attached AP documents, and prepare evidence for human review."
                    icon={<Sparkles size={19} />}
                  />
                )}
              </Panel>

              <Panel title="Case history" subtitle="Status, assignment, and reviewer comments are appended as events">
                {selectedCase.events?.length ? (
                  <div className="case-event-list">
                    {selectedCase.events.map((event) => (
                      <article className="case-event" key={event.event_id}>
                        <div>
                          <strong>{event.event_type.replace(/_/g, ' ')}</strong>
                          <span>{event.actor} · {new Date(event.created_at).toLocaleString()}</span>
                        </div>
                        <p>{Object.entries(event.details).map(([key, value]) => `${key.replace(/_/g, ' ')}: ${String(value)}`).join(' · ')}</p>
                      </article>
                    ))}
                  </div>
                ) : <EmptyState title="No history recorded" description="Case events will appear here as reviewers update the case." />}
              </Panel>
            </>
          )}
        </div>
      )}
    </>
  )
}

export function ActivityPage({ runs }: { runs: ResearchResult[] }) {
  const [selectedIndex, setSelectedIndex] = useState(Math.max(0, runs.length - 1))
  const result = runs[selectedIndex]
  const trace = toRecord(result?.execution_trace)
  const statuses = toRecord(trace.agent_status ?? result?.agent_status)
  const durations = toRecord(trace.agent_durations_ms ?? result?.agent_durations_ms)
  const metrics = toRecord(trace.agent_llm_metrics ?? result?.agent_llm_metrics)
  const statusRows = Object.entries(statuses).map(([node, status]) => ({
    node,
    status,
    duration_ms: durations[node],
  }))
  const metricRows = Object.entries(metrics).map(([agent, details]) => ({ agent, ...toRecord(details) }))
  const selectedAgents = result?.selected_agents ?? []

  return (
    <>
      <PageHeader eyebrow="ORCHESTRATION TRACE" title="Agent activity" description="Review recorded routing, node timings, verification and outputs from your assistant runs." />
      {!runs.length ? (
        <EmptyState title="No agent runs yet" description="Ask a question in the AI assistant to see the orchestration trace here." icon={<Bot size={20} />} />
      ) : (
        <>
          <Panel title="Execution history" subtitle="Runs are stored in this browser tab only">
            <label className="run-selector"><span>Choose an execution</span>
              <select value={selectedIndex} onChange={(event) => setSelectedIndex(Number(event.target.value))}>
                {runs.map((run, index) => (
                  <option value={index} key={`${run.question}-${index}`}>
                    {String(run.execution_id ?? toRecord(run.execution_trace).execution_id ?? `Run ${index + 1}`)} · {String(run.question ?? 'Question unavailable').slice(0, 72)}
                  </option>
                ))}
              </select>
            </label>
          </Panel>
          {result && (
            <>
              <div className="execution-summary">
                <div><span>Question</span><strong>{result.question ?? 'Question unavailable'}</strong></div>
                <div><span>Execution ID</span><strong>{String(trace.execution_id ?? result.execution_id ?? 'unavailable')}</strong></div>
                <div><span>Status</span><strong className={`status-word status-${result.execution_status ?? 'unknown'}`}>{result.execution_status ?? 'unavailable'}</strong></div>
                <div><span>Routing</span><strong>{String(trace.routing_mode ?? 'deterministic')}</strong></div>
              </div>
              <div className="agent-chips activity-agent-chips">
                {selectedAgents.length
                  ? selectedAgents.map((agent) => <span className="agent-chip" key={agent}><span className="status-dot online" />{agent}</span>)
                  : <span className="muted-copy">No selected agents recorded.</span>}
              </div>
              <div className="content-grid">
                <Panel title="Node execution" subtitle="Only statuses returned by the graph are shown">
                  {statusRows.length ? <DataTable rows={statusRows} columns={['node', 'status', 'duration_ms']} compact /> : <EmptyState title="No node statuses recorded" description="This run did not return detailed node status information." />}
                </Panel>
                <Panel title="Model usage" subtitle="Recorded usage by agent">
                  {metricRows.length ? <DataTable rows={metricRows} compact /> : <EmptyState title="No model metrics recorded" description="No token or latency details were returned for this run." />}
                </Panel>
              </div>
              <Panel title="Verification and caveats">
                <div className="finding-list">
                  {(result.verification_findings ?? []).map((finding) => <p className="evidence-finding" key={finding}><ShieldCheck size={14} />{finding}</p>)}
                  {(result.warnings ?? []).map((warning, index) => <p className="evidence-warning" key={`${warning}-${index}`}>{warning}</p>)}
                  {(result.errors ?? []).map((message, index) => <p className="evidence-error" key={`${message}-${index}`}>{message}</p>)}
                  {!result.verification_findings?.length && !result.warnings?.length && !result.errors?.length && <span className="muted-copy">No findings or warnings were recorded for this run.</span>}
                </div>
              </Panel>
              <Panel title="Recorded agent outputs" subtitle="Evidence and component results returned for this execution">
                {result.rag_results || result.sql_result || result.ml_results
                  ? <AssistantEvidence result={result} />
                  : <EmptyState title="No component outputs recorded" description="This execution did not return document, SQL or anomaly output." />}
              </Panel>
            </>
          )}
        </>
      )}
    </>
  )
}

export function EvaluationPage() {
  const { data, loading, error } = useLoad<EvaluationResponse>(getEvaluation)
  const report = data?.report
  const suites = toRecord(report?.suites)
  const config = toRecord(report?.configuration)
  const rag = toRecord(toRecord(suites.rag).results)
  const sql = toRecord(toRecord(suites.sql).results)
  const ml = toRecord(toRecord(suites.ml).results)
  const holdout = toRecord(ml.chronological_holdout_diagnostic)
  const agents = toRecord(toRecord(suites.agents).results)
  const safety = toRecord(toRecord(suites.safety).results)
  const safetySuite = toRecord(suites.safety)
  const ragSuiteDone = toRecord(suites.rag).status === 'completed'
  const safetyChecks = [
    { label: 'Unsafe SQL blocked before execution', passed: safetySqlPassed(safety.sql_injection_and_read_only) },
    { label: 'Retrieved text treated as untrusted', passed: safety.prompt_injection_treated_as_untrusted === true },
    { label: 'Fabricated citation rejected', passed: safety.fabricated_citation_rejected === true },
    { label: 'Unsupported numerical claim rejected', passed: safety.unsupported_numerical_claim_rejected === true },
    { label: 'Unsupported causal language flagged', passed: safety.unsupported_causal_language_flagged === true },
    { label: 'No-evidence abstention', passed: safety.missing_evidence_abstention === true },
    { label: 'Synthetic marker absent from logs', passed: safety.synthetic_sensitive_marker_absent_from_logs === true },
  ]
  const incompleteSuites = Object.entries(suites)
    .filter(([, suite]) => toRecord(suite).status !== 'completed')
    .map(([name, suite]) => ({ suite: name, status: toRecord(suite).status, error: toRecord(suite).error }))

  return (
    <>
      <PageHeader eyebrow="MEASURED PERFORMANCE" title="Evaluation" description="Review saved benchmark results, test conditions and the limitations behind each metric." actions={<span className="live-tag"><BarChart3 size={14} /> Saved report</span>} />
      {loading && <LoadingState label="Loading latest evaluation report" />}
      {error && <ErrorState message={error} />}
      {!loading && !error && !report && <EmptyState title="No evaluation report found" description="Run the evaluation command to create a machine-readable report for this workspace." icon={<Gauge size={20} />} />}
      {report && (
        <>
          <div className="evaluation-meta">
            <div><span>Latest report</span><strong>{data?.filename ?? 'Unnamed report'}</strong></div>
            <div><span>Started</span><strong>{String(report.timestamp_utc ?? 'Timestamp unavailable')}</strong></div>
            <div><span>Generation mode</span><strong>{String(config.generation_mode ?? 'Not recorded')}</strong></div>
          </div>
          {config.generation_mode && <div className="info-strip"><CircleHelp size={16} /><span>Evaluation mode: <strong>{String(config.generation_mode)}</strong>. Deterministic or mocked results do not imply live LLM performance.</span></div>}
          <div className="section-title-row"><div><h2>Core performance</h2><p>Metrics from the latest saved run</p></div></div>
          <div className="metric-grid four-metrics">
            <MetricCard label="RAG recall@k" value={asMetric(rag.mean_recall_at_k)} note={`k = ${formatValue(rag.k)}`} icon={<Search size={18} />} tone="teal" />
            <MetricCard label="RAG MRR" value={asMetric(rag.mean_reciprocal_rank)} note="Mean reciprocal rank" icon={<BookOpenText size={18} />} tone="blue" />
            <MetricCard label="SQL accuracy" value={asMetric(sql.execution_accuracy)} note={`${formatValue(sql.case_count)} mocked cases`} icon={<Database size={18} />} tone="violet" />
            <MetricCard label="Holdout precision" value={asMetric(holdout.precision)} note={`Recall ${asMetric(holdout.recall)}`} icon={<AlertTriangle size={18} />} tone="amber" />
          </div>

          <div className="content-grid evaluation-grid">
            <Panel title="RAG retrieval" subtitle={String(toRecord(suites.rag).status ?? 'not evaluated')}>
              {ragSuiteDone ? (
                <>
                  <div className="metric-list">
                    <MetricLine label={`Precision@${formatValue(rag.k)}`} value={asMetric(rag.mean_precision_at_k)} />
                    <MetricLine label={`Recall@${formatValue(rag.k)}`} value={asMetric(rag.mean_recall_at_k)} />
                    <MetricLine label="Mean reciprocal rank" value={asMetric(rag.mean_reciprocal_rank)} />
                    <MetricLine label="Source-document accuracy" value={asMetric(rag.source_document_accuracy)} />
                    <MetricLine label="Page-citation correctness" value={asMetric(rag.page_citation_correctness_rate)} />
                  </div>
                  {rag.answer_generation_evaluated === false && <p className="panel-footnote">These numbers evaluate retrieval only—not answer generation or live citation quality.</p>}
                </>
              ) : <EmptyState title="RAG metrics unavailable" description={String(toRecord(suites.rag).error ?? 'No completed RAG evaluation in this report.')} />}
            </Panel>
            <Panel title="Agent orchestration" subtitle={String(toRecord(suites.agents).status ?? 'not evaluated')}>
              <div className="metric-list">
                <MetricLine label="Routing accuracy" value={asMetric(agents.routing_accuracy)} />
                <MetricLine label="Graph completion" value={asMetric(agents.graph_completion_rate)} />
                <MetricLine label="Verification output" value={asMetric(agents.verification_rate)} />
                <MetricLine label="Structured response" value={asMetric(agents.response_structure_rate)} />
              </div>
              {typeof agents.execution_mode === 'string' && <p className="panel-footnote">{agents.execution_mode}</p>}
            </Panel>
            <Panel title="Text-to-SQL" subtitle={String(toRecord(suites.sql).status ?? 'not evaluated')}>
              <div className="metric-list">
                <MetricLine label="Mocked execution accuracy" value={asMetric(sql.execution_accuracy)} />
                <MetricLine label="Execution success rate" value={asMetric(sql.sql_execution_success_rate)} />
                <MetricLine label="Schema adherence" value={asMetric(sql.schema_adherence_rate)} />
                <MetricLine label="Cases" value={formatValue(sql.case_count)} />
              </div>
              {typeof sql.generation_source === 'string' && <p className="panel-footnote">{sql.generation_source}</p>}
            </Panel>
            <Panel title="Anomaly model" subtitle="Chronological holdout diagnostic">
              <div className="metric-list">
                <MetricLine label="Precision" value={asMetric(holdout.precision)} />
                <MetricLine label="Recall" value={asMetric(holdout.recall)} />
                <MetricLine label="F1 score" value={asMetric(holdout.f1)} />
                <MetricLine label="ROC-AUC" value={asMetric(holdout.roc_auc)} />
                <MetricLine label="Average precision" value={asMetric(holdout.average_precision)} />
              </div>
              <p className="panel-footnote">Synthetic anomaly prevalence: {formatValue(toRecord(ml.class_imbalance).anomaly_prevalence)}. A model flag is not a fraud determination.</p>
            </Panel>
          </div>

          {safetySuite.status === 'completed' && (
            <Panel title="Safety checks" subtitle="Recorded evaluation outcomes, not a general security certification">
              <div className="safety-check-list">
                {safetyChecks.map(({ label, passed }) => (
                  <div className="safety-check-row" key={label}>
                    <span className={passed ? 'safety-result pass' : 'safety-result fail'}>{passed ? 'PASS' : 'FAIL'}</span>
                    <span>{label}</span>
                  </div>
                ))}
              </div>
            </Panel>
          )}
          {incompleteSuites.length > 0 && (
            <Panel title="Incomplete evaluation suites" subtitle="Only completed suites should be interpreted as measured results">
              <DataTable rows={incompleteSuites} columns={['suite', 'status', 'error']} compact />
            </Panel>
          )}
          {ragSuiteDone && Array.isArray(rag.cases) && (
            <Panel title="RAG test cases" subtitle={`${rag.cases.length} questions in the benchmark`}>
              <DataTable rows={rag.cases as Array<Record<string, unknown>>} compact />
            </Panel>
          )}
          {Array.isArray(ml.threshold_diagnostics) && (
            <Panel title="Anomaly threshold diagnostics" subtitle="Recorded diagnostic values from the report">
              <DataTable rows={ml.threshold_diagnostics as Array<Record<string, unknown>>} compact />
            </Panel>
          )}
          <details className="report-details">
            <summary><span>Report configuration and artifact integrity</span><ChevronDownIcon open={false} /></summary>
            <pre>{JSON.stringify({ configuration: config, artifact_integrity: report.artifact_integrity, secrets_included: report.secrets_included }, null, 2)}</pre>
          </details>
          <div className="caveat-strip"><AlertTriangle size={17} /><span>Benchmark scores do not establish production suitability. Always read the dataset, sample-size and evaluation-mode limitations alongside these metrics.</span></div>
        </>
      )}
    </>
  )
}

function MetricLine({ label, value }: { label: string; value: string }) {
  return <div className="metric-line"><span>{label}</span><strong>{value}</strong></div>
}

function asMetric(value: unknown): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—'
}

function safetySqlPassed(value: unknown): boolean {
  const checks = toRecord(value)
  return typeof checks.passed_count === 'number' &&
    typeof checks.case_count === 'number' &&
    checks.passed_count === checks.case_count
}

function anomalyEvidenceRows(record: AnomalyRecord): Array<Record<string, unknown>> {
  const median = typeof record.vendor_history_median_amount === 'number'
    ? record.vendor_history_median_amount
    : null
  const amountMultiple = median && median > 0
    ? `${(record.amount / median).toFixed(2)}×`
    : 'Unavailable'
  return [
    { field: 'Anomaly score (not probability)', value: record.anomaly_score },
    { field: 'Observed amount', value: formatAmount(record.amount, record.currency) },
    { field: 'Vendor training median', value: median === null ? 'Unavailable' : formatAmount(median, record.currency) },
    { field: 'Amount / vendor median', value: amountMultiple },
    { field: 'Vendor robust deviation', value: record.vendor_robust_amount_deviation },
    { field: 'Global robust deviation', value: record.global_robust_amount_deviation },
    { field: 'Vendor history rows', value: record.vendor_history_transaction_count },
    { field: 'Transaction type / status', value: `${record.transaction_type ?? '—'} / ${record.status ?? '—'}` },
  ]
}

export function KnowledgeGraphPage() {
  const { data: vendors, loading: vendorsLoading, error: vendorsError } = useLoad<Vendor[]>(getVendors)
  const [selectedVendorId, setSelectedVendorId] = useState('')
  const vendorId = vendors?.some((item) => item.vendor_id === selectedVendorId)
    ? selectedVendorId
    : vendors?.[0]?.vendor_id ?? ''
  const [graphState, setGraphState] = useState<{
    vendorId: string
    graph: KnowledgeGraph | null
    error: string | null
  }>({ vendorId: '', graph: null, error: null })

  useEffect(() => {
    if (!vendorId) return
    let active = true
    getKnowledgeGraph(vendorId)
      .then((value) => {
        if (active) setGraphState({ vendorId, graph: value, error: null })
      })
      .catch((cause: unknown) => {
        if (active) setGraphState({
          vendorId,
          graph: null,
          error: cause instanceof Error ? cause.message : 'The vendor graph could not be loaded.',
        })
      })
    return () => { active = false }
  }, [vendorId])

  const vendor = vendors?.find((item) => item.vendor_id === vendorId)
  const hasCurrentGraph = graphState.vendorId === vendorId
  const graph = hasCurrentGraph ? graphState.graph : null
  const graphLoading = Boolean(vendorId) && !hasCurrentGraph
  const graphError = hasCurrentGraph ? graphState.error : null
  return (
    <>
      <PageHeader eyebrow="LEDGER RELATIONSHIPS" title="Knowledge graph" description="Explore vendor links to categories, transaction groups and payment states—all derived from the local database." />
      <div className="caveat-strip"><Network size={17} /><span>Relationships and totals come from synthetic records. Transactions remain grouped by currency; this is a relationship view, not causal analysis.</span></div>
      <Panel title="Vendor relationship map" subtitle="Select a vendor to inspect its recorded relationships" action={
        <label className="select-compact vendor-select">
          <span className="sr-only">Select vendor</span>
          <select value={vendorId} disabled={!vendors?.length} onChange={(event) => setSelectedVendorId(event.target.value)}>
            {(vendors ?? []).map((item) => <option key={item.vendor_id} value={item.vendor_id}>{item.vendor_name} · {item.vendor_id}</option>)}
          </select>
        </label>
      }>
        {vendorsLoading && <LoadingState label="Loading vendors" />}
        {vendorsError && <ErrorState message={vendorsError} />}
        {graphLoading && <LoadingState label="Building the selected vendor graph" />}
        {graphError && <ErrorState message={graphError} />}
        {!vendorsLoading && vendors?.length === 0 && <EmptyState title="No vendors found" description="The financial database does not contain any vendor records." />}
        {graph && vendor && !graphLoading && (
          <>
            <div className="graph-summary">
              <div><span>Selected vendor</span><strong>{vendor.vendor_name}</strong></div>
              <div><span>Category</span><strong>{vendor.category}</strong></div>
              <div><span>Nodes / links</span><strong>{graph.nodes.length} / {graph.edges.length}</strong></div>
            </div>
            <GraphVisualization graph={graph} />
          </>
        )}
      </Panel>
      {graph && (
        <div className="content-grid">
          <Panel title="Entities" subtitle="Financial entities and aggregate groups"><DataTable rows={graph.nodes.map(({ kind, label, node_id }) => ({ kind, label, node_id }))} columns={['kind', 'label', 'node_id']} compact /></Panel>
          <Panel title="Recorded relationships" subtitle="Counts and amounts are observed database facts"><DataTable rows={graph.edges.map(({ source, target, relationship, record_count, total_amount, currency }) => ({ source, target, relationship, record_count, total_amount, currency }))} compact /></Panel>
        </div>
      )}
    </>
  )
}

function GraphVisualization({ graph }: { graph: KnowledgeGraph }) {
  const vendor = graph.nodes.find((node) => node.kind === 'vendor')
  const others = graph.nodes.filter((node) => node.kind !== 'vendor')
  if (!vendor || !others.length) {
    return <EmptyState title="No linked records" description="This vendor has no linked category, transaction or payment groups." />
  }
  const height = Math.max(390, 105 + others.length * 82)
  const centerY = height / 2
  const rowY = others.map((_node, index) => 54 + index * ((height - 110) / Math.max(1, others.length - 1)))
  const positions = new Map<string, { x: number; y: number }>([[vendor.node_id, { x: 228, y: centerY }]])
  others.forEach((node, index) => positions.set(node.node_id, { x: 760, y: rowY[index] }))
  return (
    <div className="graph-canvas">
      <svg viewBox={`0 0 1000 ${height}`} role="img" aria-label="Vendor relationship graph">
        <defs>
          <marker id="graphArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#b9a9bf" />
          </marker>
        </defs>
        {graph.edges.map((edge) => {
          const source = positions.get(edge.source)
          const target = positions.get(edge.target)
          if (!source || !target) return null
          const label = edge.record_count === null
            ? edge.relationship.replace(/_/g, ' ').toLowerCase()
            : `${edge.record_count} records · ${formatAmount(edge.total_amount, edge.currency || 'units')}`
          return (
            <g key={`${edge.source}-${edge.target}`}>
              <path d={`M ${source.x + 150} ${source.y} C 470 ${source.y}, 515 ${target.y}, ${target.x - 156} ${target.y}`} stroke="#d7cbdc" strokeWidth="1.5" fill="none" markerEnd="url(#graphArrow)" />
              <text x="498" y={(source.y + target.y) / 2 - 7} textAnchor="middle" fill="#8b7b91" fontSize="12">{label}</text>
            </g>
          )
        })}
        <GraphNodeShape node={vendor} position={{ x: 228, y: centerY }} />
        {others.map((node) => <GraphNodeShape key={node.node_id} node={node} position={positions.get(node.node_id)!} />)}
      </svg>
    </div>
  )
}

function GraphNodeShape({ node, position }: { node: GraphNode; position: { x: number; y: number } }) {
  const fill = node.kind === 'vendor' ? '#f0e5f2' : node.kind === 'category' ? '#f1ebf5' : node.kind === 'transaction_group' ? '#eee8f2' : '#f8efe5'
  const stroke = node.kind === 'vendor' ? '#9563a0' : node.kind === 'category' ? '#a58caf' : node.kind === 'transaction_group' ? '#a47aaf' : '#c39765'
  const label = node.label.length > 42 ? `${node.label.slice(0, 39)}…` : node.label
  return (
    <g transform={`translate(${position.x},${position.y})`}>
      <title>{node.label}</title>
      <rect x="-150" y="-25" width="300" height="50" rx="13" fill={fill} stroke={stroke} strokeWidth="1.2" />
      <text x="0" y="5" fill="#503858" fontSize="14" fontWeight="600" textAnchor="middle">{label}</text>
      <text x="0" y="42" fill="#8b7b91" fontSize="10" letterSpacing="1.4" textAnchor="middle">{node.kind.replace(/_/g, ' ').toUpperCase()}</text>
    </g>
  )
}

function toRecord(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
}
