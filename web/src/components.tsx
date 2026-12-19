import type { ReactNode } from 'react'
import { AlertCircle, ArrowUpRight, LoaderCircle } from 'lucide-react'
import { formatValue, humanize } from './format'

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string
  title: string
  description: string
  actions?: ReactNode
}) {
  return (
    <div className="page-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {actions ? <div className="page-heading-actions">{actions}</div> : null}
    </div>
  )
}

export function MetricCard({
  label,
  value,
  note,
  icon,
  tone = 'blue',
}: {
  label: string
  value: string
  note: string
  icon: ReactNode
  tone?: 'blue' | 'teal' | 'violet' | 'amber'
}) {
  return (
    <article className="metric-card">
      <div className={`metric-icon tone-${tone}`}>{icon}</div>
      <div className="metric-copy">
        <div className="metric-label">{label}</div>
        <strong>{value}</strong>
        <span>{note}</span>
      </div>
    </article>
  )
}

export function Panel({
  title,
  subtitle,
  children,
  action,
  className = '',
}: {
  title: string
  subtitle?: string
  children: ReactNode
  action?: ReactNode
  className?: string
}) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          {subtitle ? <p>{subtitle}</p> : null}
        </div>
        {action ? <div className="panel-action">{action}</div> : null}
      </div>
      {children}
    </section>
  )
}

export function LoadingState({ label = 'Loading workspace' }: { label?: string }) {
  return (
    <div className="state-box">
      <LoaderCircle className="spin" size={18} />
      <span>{label}</span>
    </div>
  )
}

export function ErrorState({ message }: { message: string }) {
  return (
    <div className="state-box error-state" role="alert">
      <AlertCircle size={18} />
      <span>{message}</span>
    </div>
  )
}

export function EmptyState({
  title,
  description,
  icon,
}: {
  title: string
  description: string
  icon?: ReactNode
}) {
  return (
    <div className="empty-state">
      {icon}
      <strong>{title}</strong>
      <p>{description}</p>
    </div>
  )
}

export function DataTable<T extends Record<string, unknown>>({
  rows,
  columns,
  onRowClick,
  rowKey,
  compact = false,
}: {
  rows: T[]
  columns?: string[]
  onRowClick?: (row: T) => void
  rowKey?: string
  compact?: boolean
}) {
  const headers = columns ?? (rows[0] ? Object.keys(rows[0]) : [])
  if (!rows.length) {
    return <EmptyState title="No records" description="There is no data to display for this selection." />
  }
  return (
    <div className={`table-wrap${compact ? ' table-compact' : ''}`}>
      <table>
        <thead>
          <tr>{headers.map((header) => <th key={header}>{humanize(header)}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr
              key={String(rowKey ? row[rowKey] : index)}
              className={onRowClick ? 'clickable-row' : undefined}
              onClick={onRowClick ? () => onRowClick(row) : undefined}
              tabIndex={onRowClick ? 0 : undefined}
              onKeyDown={onRowClick ? (event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                  event.preventDefault()
                  onRowClick(row)
                }
              } : undefined}
            >
              {headers.map((header) => <td key={header}>{formatValue(row[header])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function LinkButton({
  href,
  children,
}: {
  href: string
  children: ReactNode
}) {
  return (
    <a className="text-link" href={href}>
      {children}
      <ArrowUpRight size={14} />
    </a>
  )
}
