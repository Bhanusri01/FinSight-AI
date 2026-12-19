import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { EmptyState, Panel } from './components'
import { formatAmount } from './format'
import type { AnomalyRecord, OverviewData } from './types'

const chartColors = ['#8c5a99', '#b58bc0', '#d2b7d8', '#70417e', '#c27d9d']
const tooltipStyle = {
  backgroundColor: '#ffffff',
  border: '1px solid #eadfeb',
  borderRadius: 9,
  color: '#4b3152',
  fontSize: 12,
}

type OverviewChartProps = {
  type: 'overview'
  data: OverviewData
  currency: string
  currencies: string[]
  onCurrencyChange: (value: string) => void
}

type AnomalyChartProps = {
  type: 'anomalies'
  records: AnomalyRecord[]
}

export default function DataVisualizations(props: OverviewChartProps | AnomalyChartProps) {
  if (props.type === 'overview') {
    const { data, currency, currencies, onCurrencyChange } = props
    const transactions = data.transactions.filter((row) => String(row.currency) === currency)
    const paymentStatuses = [...new Set(data.payment_trend.map((row) => row.payment_status))]
    const monthlyPayments = data.payment_trend.reduce<Array<Record<string, string | number>>>((rows, record) => {
      const row = rows.find((item) => item.month === record.month) ?? { month: record.month }
      row[record.payment_status] = record.amount_total
      if (!rows.includes(row)) rows.push(row)
      return rows
    }, [])

    return (
      <>
        <Panel title="Cash flow" subtitle="Monthly opening balance, inflows and outflows">
          {data.cash.length ? (
            <div className="chart-area">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data.cash} margin={{ top: 12, right: 12, bottom: 0, left: -12 }}>
                  <defs>
                    <linearGradient id="inflowFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#9b6aa6" stopOpacity={0.24} />
                      <stop offset="100%" stopColor="#9b6aa6" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="outflowFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#c3a2cb" stopOpacity={0.22} />
                      <stop offset="100%" stopColor="#c3a2cb" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#eee6f0" vertical={false} />
                  <XAxis dataKey="month" tickLine={false} axisLine={false} tick={{ fill: '#95879a', fontSize: 11 }} />
                  <YAxis tickLine={false} axisLine={false} tick={{ fill: '#95879a', fontSize: 11 }} tickFormatter={(value: number) => `${Math.round(value / 1000)}k`} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(value) => formatAmount(chartNumber(value))} />
                  <Legend wrapperStyle={{ fontSize: 11, color: '#806f85' }} />
                  <Area type="monotone" dataKey="total_inflows" name="Inflows" stroke="#8c5a99" fill="url(#inflowFill)" strokeWidth={2} />
                  <Area type="monotone" dataKey="total_outflows" name="Outflows" stroke="#b58bc0" fill="url(#outflowFill)" strokeWidth={2} />
                  <Line type="monotone" dataKey="closing_balance" name="Closing balance" stroke="#bc8d59" dot={false} strokeWidth={1.8} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : <EmptyState title="No cash-flow records" description="The local dataset has no monthly cash-balance rows." />}
        </Panel>

        <Panel title="Payment status" subtitle="Invoice value by month and payment status">
          {data.payment_trend.length ? (
            <div className="chart-area">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={monthlyPayments} margin={{ top: 12, right: 8, bottom: 0, left: -12 }}>
                  <CartesianGrid stroke="#eee6f0" vertical={false} />
                  <XAxis dataKey="month" tickLine={false} axisLine={false} tick={{ fill: '#95879a', fontSize: 11 }} />
                  <YAxis tickLine={false} axisLine={false} tick={{ fill: '#95879a', fontSize: 11 }} tickFormatter={(value: number) => `${Math.round(value / 1000)}k`} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(value) => formatAmount(chartNumber(value))} />
                  <Legend wrapperStyle={{ fontSize: 11, color: '#806f85' }} />
                  {paymentStatuses.map((status, index) => (
                    <Area key={status} type="monotone" dataKey={status} stackId="1" stroke={chartColors[index % chartColors.length]} fill={chartColors[index % chartColors.length]} fillOpacity={0.2} />
                  ))}
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : <EmptyState title="No payment data" description="Invoice payment history is not available." />}
        </Panel>

        <Panel
          title="Transaction mix"
          subtitle="Completed activity, grouped by transaction type"
          action={currencies.length > 1 ? (
            <label className="select-compact">
              <span className="sr-only">Currency</span>
              <select value={currency} onChange={(event) => onCurrencyChange(event.target.value)}>
                {currencies.map((item) => <option key={item} value={item}>{item}</option>)}
              </select>
            </label>
          ) : null}
        >
          {transactions.length ? (
            <div className="chart-area chart-area-short">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={transactions} layout="vertical" margin={{ top: 3, right: 10, bottom: 0, left: 16 }}>
                  <CartesianGrid stroke="#eee6f0" horizontal={false} />
                  <XAxis type="number" tickLine={false} axisLine={false} tick={{ fill: '#95879a', fontSize: 11 }} />
                  <YAxis type="category" dataKey="transaction_type" tickLine={false} axisLine={false} tick={{ fill: '#806f85', fontSize: 11 }} width={74} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(value) => formatAmount(chartNumber(value), currency)} />
                  <Bar dataKey="amount_total" name={`Amount (${currency || 'units'})`} fill="#9865a4" radius={[0, 5, 5, 0]} barSize={20} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : <EmptyState title="No transaction totals" description="Completed transactions are not available for this currency." />}
        </Panel>
      </>
    )
  }

  const grouped = new Map<string, number>()
  for (const record of props.records) {
    if (record.predicted_anomaly) grouped.set(record.vendor_id, (grouped.get(record.vendor_id) ?? 0) + 1)
  }
  const amountBreakdown = [...grouped.entries()].map(([vendor, count]) => ({ vendor, count }))
  return (
    <Panel title="Potential anomalies by vendor" subtitle="Counts among the currently displayed page">
      {amountBreakdown.length ? (
        <div className="chart-area chart-area-short">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={amountBreakdown} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
              <CartesianGrid stroke="#eee6f0" vertical={false} />
              <XAxis dataKey="vendor" tickLine={false} axisLine={false} tick={{ fill: '#95879a', fontSize: 10 }} />
              <YAxis allowDecimals={false} tickLine={false} axisLine={false} tick={{ fill: '#95879a', fontSize: 11 }} />
              <Tooltip contentStyle={tooltipStyle} />
              <Bar dataKey="count" name="Flagged rows" fill="#b77d91" radius={[5, 5, 0, 0]} barSize={25} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : <EmptyState title="No flagged rows on this page" description="Try another page or remove filters to inspect more records." />}
    </Panel>
  )
}

function chartNumber(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0
}
