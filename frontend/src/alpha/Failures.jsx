import { useState } from 'react'
import { useData } from './api'
import { Badge, Button, Card, Empty, Load, Stat, Table, Td, bps, int } from './ui'

const R = (label) => ({ label, right: true })
const VERDICT_TONE = { against: 'bad', inconclusive: 'warn', edge_but_rejected: 'wait', no_data: 'off' }

export const VerdictBadge = ({ v }) => <Badge tone={VERDICT_TONE[v.key]}>{v.label}</Badge>

const Counts = ({ title, note, rows }) => {
  const total = rows.reduce((a, [, n]) => a + n, 0) || 1
  return (
    <Card title={title} note={note}>
      <ol className="space-y-2">
        {rows.map(([label, n]) => (
          <li key={label} className="grid grid-cols-[minmax(0,1fr)_3rem] items-center gap-x-3 sm:grid-cols-[16rem_1fr_3rem]">
            <span className="text-sm text-slate-300">{label}</span>
            <span className="order-3 col-span-2 h-2 rounded bg-slate-700 sm:order-none sm:col-span-1">
              <span className="block h-2 rounded bg-[#338ced]" style={{ width: `${(n / total) * 100}%` }} />
            </span>
            <span className="text-right font-semibold tabular-nums text-white">{n}</span>
          </li>
        ))}
      </ol>
    </Card>
  )
}

/** The six questions for one hypothesis, used in the list and in the evidence report. */
export function Diagnosis({ d }) {
  const s = d.sample, c = d.costs, r = d.regime
  const rows = [
    ['Why it failed', d.failed ? `${d.cause_label}. Stopped at “${d.failed_gate_name}”: ${d.gate_detail}` : 'It did not fail.'],
    ['Sample size', s.too_few ? `Too small: ${s.trades} trades, ${s.min_trades} needed.` : `${s.trades} trades, enough to judge.`
      + (s.trades_needed && s.trades_needed > s.trades ? ` At the same average it would need about ${int(s.trades_needed)} to be significant.` : '')],
    ['Stability', s.folds ? `Profitable in ${s.folds_profitable} of ${s.folds} test periods${s.unstable ? '; results swing between profit and loss.' : '.'}` : 'No test periods with trades.'],
    ['Regimes', r.best ? `${r.concentrated ? 'Concentrated: ' : ''}${r.best} gave ${Math.round((r.best_share || 0) * 100)}% of the before-cost profit.` : 'No regime made money before costs.'],
    ['Costs', c.gross == null ? 'n/a' : `${bps(c.gross)} before costs, ${bps(c.net)} after (${bps(c.cost)} cost per trade).`
      + (c.costs_killed_it ? (c.real_before_costs ? ' Real before costs, wiped out by them.' : ' Positive before costs, but not significantly.') : '')],
    ['How sure', d.verdict.detail],
  ]
  return (
    <dl className="divide-y divide-slate-700">
      {rows.map(([k, v]) => (
        <div key={k} className="grid gap-1 py-2.5 sm:grid-cols-[9rem_1fr] sm:gap-4">
          <dt className="text-sm text-slate-400">{k}</dt><dd className="text-sm text-slate-200">{v}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Failures({ job, onOpen }) {
  const q = useData(`/failures${job ? `?job=${job}` : ''}`)
  const [cause, setCause] = useState('all')
  return <Load q={q}>{({ summary: s, items, job: j }) => !s ? <Empty title="No finished jobs">Failure analysis appears once a discovery job has finished.</Empty> : (
    <div className="space-y-6">
      <Card title={`Why job ${j}'s hypotheses failed`} note={s.headline}>
        <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
          <Stat label="Failed" value={`${s.failed} of ${s.candidates}`} />
          <Stat label="Too few trades" value={int(s.too_few_trades)} />
          <Stat label="Unstable" value={int(s.unstable)} />
          <Stat label="One regime" value={int(s.regime_concentrated)} />
          <Stat label="Killed by costs" value={int(s.profitable_before_costs_only)} sub={`${s.real_before_costs_only} significant before costs`} />
        </div>
      </Card>
      {s.failed > 0 && (
        <div className="grid gap-6 lg:grid-cols-2">
          <Counts title="Main cause" note="One per hypothesis: the most specific reason for the first gate it failed." rows={Object.entries(s.by_cause)} />
          <Counts title="How sure we are" note="From the 90% range of its result per trade on fresh data, after costs." rows={Object.entries(s.by_verdict)} />
        </div>
      )}
      {s.failed > 0 && (
        <Card title="Every failed hypothesis" actions={
          <label className="text-sm text-slate-300">Cause <select value={cause} onChange={(e) => setCause(e.target.value)} className="ml-1 rounded border border-slate-600 bg-slate-700 px-2 py-1 text-white">
            <option value="all">All ({s.failed})</option>{Object.keys(s.by_cause).map((k) => <option key={k}>{k}</option>)}</select></label>}>
          <Table head={['Hypothesis', 'Main cause', R('Trades'), R('Before costs'), R('After costs'), 'How sure', '']}>
            {items.filter((d) => d.failed && (cause === 'all' || d.cause_label === cause)).map((d) => (
              <tr key={d.id}>
                <Td className="min-w-[18rem] text-white">{d.title}</Td>
                <Td className="whitespace-nowrap">{d.cause_label}<div className="text-slate-400">{d.failed_gate_name}</div></Td>
                <Td right>{d.sample.trades}</Td><Td right>{bps(d.costs.gross)}</Td><Td right>{bps(d.costs.net)}</Td>
                <Td><VerdictBadge v={d.verdict} /></Td>
                <Td><Button onClick={() => onOpen(d.id)} aria-label={`Open report: ${d.title}`}>Report</Button></Td>
              </tr>
            ))}
          </Table>
        </Card>
      )}
    </div>
  )}</Load>
}
