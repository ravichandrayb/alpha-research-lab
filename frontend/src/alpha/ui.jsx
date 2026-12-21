import { AlertTriangle, CheckCircle2, CircleDashed, Clock, XCircle } from 'lucide-react'

const none = (v) => v === null || v === undefined || Number.isNaN(v)
export const bps = (v, d = 1) => (none(v) ? 'n/a' : `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(d)} bps`)
export const pct = (v, d = 0) => (none(v) ? 'n/a' : `${(v * 100).toFixed(d)}%`)
export const int = (v) => (none(v) ? 'n/a' : v.toLocaleString('en-IN'))
export const rupees = (v) => (none(v) ? 'n/a' : `${v < 0 ? '−' : ''}₹${Math.abs(Math.round(v)).toLocaleString('en-IN')}`)
export const num = (v, d = 2) => (none(v) ? 'n/a' : v.toFixed(d))
export const day = (s) => (s ? new Date(s).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' }) : 'n/a')
export const time = (s) => (s ? new Date(s).toLocaleString('en-IN', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false }) : 'n/a')

export const Card = ({ title, note, actions, children, className = '' }) => (
  <section className={`rounded-lg border border-slate-700 bg-slate-800 p-5 ${className}`}>
    {(title || actions) && (
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="font-semibold text-white">{title}</h3>
          {note && <p className="mt-1 max-w-prose text-sm text-slate-400">{note}</p>}
        </div>
        {actions}
      </div>
    )}
    {children}
  </section>
)

const TONES = {
  good: ['text-emerald-300 bg-emerald-500/10', CheckCircle2],
  bad: ['text-red-300 bg-red-500/10', XCircle],
  warn: ['text-amber-300 bg-amber-500/10', AlertTriangle],
  wait: ['text-slate-300 bg-slate-600/40', Clock],
  off: ['text-slate-400 bg-slate-700/50', CircleDashed],
}
export const Badge = ({ tone = 'off', children }) => {
  const [cls, Icon] = TONES[tone]
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded px-2 py-0.5 text-sm ${cls}`}>
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />{children}
    </span>
  )
}

export const Stat = ({ label, value, sub }) => (
  <div>
    <div className="text-sm text-slate-400">{label}</div>
    <div className="mt-0.5 text-xl font-semibold tabular-nums text-white">{value}</div>
    {sub && <div className="text-sm text-slate-400">{sub}</div>}
  </div>
)

export const Button = ({ kind = 'plain', className = '', ...p }) => (
  <button
    {...p}
    className={`rounded-lg px-4 py-2 text-sm font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400 disabled:cursor-not-allowed disabled:opacity-50 ${
      kind === 'main' ? 'bg-emerald-500 text-slate-900 hover:bg-emerald-400' : 'bg-slate-700 text-white hover:bg-slate-600'} ${className}`}
  />
)

export const Problem = ({ children }) => (
  <div role="alert" className="flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-sm text-red-200">
    <XCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />{children}
  </div>
)

export const Empty = ({ title, children }) => (
  <div className="rounded-lg border border-dashed border-slate-600 p-8 text-center">
    <p className="font-medium text-white">{title}</p>
    <p className="mx-auto mt-1 max-w-prose text-sm text-slate-400">{children}</p>
  </div>
)

/** Wraps any screen's data: loading, failure and empty states in one place. */
export const Load = ({ q, children }) => {
  if (q.data) return <>{q.error && <div className="mb-4"><Problem>{q.error}</Problem></div>}{children(q.data)}</>
  if (q.error) return <Problem>{q.error}</Problem>
  return <p className="py-8 text-center text-slate-400">Loading…</p>
}

export const Table = ({ head, children }) => (
  <div className="overflow-x-auto">
    <table className="w-full text-left text-sm">
      <thead>
        <tr className="border-b border-slate-600 text-slate-400">
          {head.map((h, i) => <th key={i} scope="col" className={`whitespace-nowrap py-2 pr-4 font-medium ${h.right ? 'text-right' : ''}`}>{h.label ?? h}</th>)}
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-700">{children}</tbody>
    </table>
  </div>
)
export const Td = ({ right, className = '', ...p }) => <td {...p} className={`py-2.5 pr-4 align-top ${right ? 'whitespace-nowrap text-right tabular-nums' : ''} ${className}`} />
