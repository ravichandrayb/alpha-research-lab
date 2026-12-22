import { useState } from 'react'
import { get, post, useData } from './api'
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
    ['Sample size', (s.too_few ? `Too small: ${s.trades} trades, ${s.min_trades} needed.` : `${s.trades} trades.`)
      + (s.mde != null ? ` The smallest after-cost edge this many trades could reliably detect is ${bps(s.mde)}${s.evidence === 'underpowered' ? ', more than the whole cost of a trade, so a real edge could have been missed' : ''}.` : '')
      + (s.trades_needed && s.trades_needed > s.trades ? ` At the same average it would need about ${int(s.trades_needed)} trades${s.sessions_needed ? ` (${int(s.sessions_needed)} sessions)` : ''} to be significant.` : '')],
    ['Stability', s.folds ? `Profitable in ${s.folds_profitable} of ${s.folds} test periods${s.unstable ? '; results swing between profit and loss.' : '.'}` : 'No test periods with trades.'],
    ['Regimes', r.best ? `${r.concentrated ? 'Concentrated: ' : ''}${r.best} gave ${Math.round((r.best_share || 0) * 100)}% of the before-cost profit.` : 'No regime made money before costs.'],
    ['Costs', c.gross == null ? 'n/a' : `${bps(c.gross)} before costs, ${bps(c.net)} after (${bps(c.cost)} cost per trade).`
      + (c.costs_killed_it ? (c.real_before_costs ? ' Real before costs, wiped out by them.' : ' Positive before costs, but not significantly.') : '')],
    ['Market drift', d.drift?.baseline == null ? 'n/a' : `Simply holding the same way for the same time made ${bps(d.drift.baseline)} per trade over these sessions`
      + (d.drift.mostly_drift ? ', most of its before-cost result.' : `; this condition added ${bps(d.drift.excess)} on top.`)],
    ['Family', !d.family ? 'n/a' : d.family.size === 1 ? 'An independent idea: no other candidate was similar.'
      : d.family.lead ? `Leads a family of ${d.family.size} similar candidates; only the lead is tested for significance on fresh data.`
        : `One of ${d.family.size} variations of candidate ${d.family.lead_id}, which was tested in its place.`],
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

const COST_ROWS = [['stt', 'STT (sell side)'], ['exchange', 'Exchange charges'], ['brokerage', 'Brokerage'], ['gst', 'GST'], ['stamp', 'Stamp duty'], ['sebi', 'SEBI fee'], ['slippage', 'Slippage (assumed)']]

function Costs({ symbol, b }) {
  const q = useData(`/costs?symbol=${symbol}`)
  return (
    <Card title="Where the cost per trade comes from" note="A futures round trip at this job's typical price and today's rates, in basis points of notional. Only slippage is an assumption.">
      <Table head={['Part', R('bps')]}>
        {COST_ROWS.map(([k, label]) => <tr key={k}><Td className="text-white">{label}</Td><Td right>{(b[k] ?? 0).toFixed(2)}</Td></tr>)}
        <tr><Td className="font-semibold text-white">Total</Td><Td right className="font-semibold text-white">{b.total.toFixed(2)}</Td></tr>
      </Table>
      <Load q={q}>{(r) => (
        <div className="mt-4 space-y-2 text-sm text-slate-300">
          <p>{r.measured_spread ? `Measured over ${int(r.measured_spread.quotes)} futures quotes, the half-spread is ${r.measured_spread.median.toFixed(2)} bps (90th percentile ${r.measured_spread.p90.toFixed(2)}), against ${r.assumed_slippage_per_side} bp assumed per side.`
            : 'The futures spread has not been measured yet. Leave `live` running in market hours: it records the bid and ask every 5 minutes.'}</p>
          {r.option_route && <p>The same exposure through one at-the-money option would cost about {r.option_route.CE.total.toFixed(1)} bps (call) or {r.option_route.PE.total.toFixed(1)} bps (put), from the latest recorded quotes, before time decay.</p>}
        </div>
      )}</Load>
    </Card>
  )
}

function Coverage({ rows }) {
  return (
    <Card title="What was searched" note="Every direction and holding period, on the discovery period. Hold-only is what simply holding that way made; Real counts conditions that beat it before costs after counting every attempt.">
      <Table head={['Side', R('Hold'), R('Tested'), R('Hold-only'), R('Best before costs'), R('Real'), R('Clear costs'), R('Shortlisted')]}>
        {rows.map((c) => (
          <tr key={c.direction + c.minutes}>
            <Td className="capitalize text-white">{c.direction}</Td><Td right>{c.minutes} min</Td><Td right>{int(c.tested)}</Td><Td right>{bps(c.baseline_bps)}</Td>
            <Td right>{bps(c.best_gross_bps)}</Td><Td right>{int(c.real_before_costs)}</Td><Td right>{int(c.clear_costs)}</Td><Td right>{c.shortlisted}</Td>
          </tr>
        ))}
      </Table>
    </Card>
  )
}

function Families({ fams, onOpen }) {
  const shown = fams.filter((f) => f.size > 1)
  return (
    <Card title={`${fams.length} independent ideas`} note="Candidates that share conditions, enter on the same bars or move together on the discovery period are one idea. Only each family's lead is tested for significance on fresh data.">
      {shown.length === 0 ? <p className="text-sm text-slate-400">Every candidate was an independent idea.</p> : (
        <Table head={['Family', R('Size'), 'Shared conditions', 'Lead', '']}>
          {shown.map((f) => (
            <tr key={f.family}>
              <Td className="text-white">{f.family}</Td><Td right>{f.size}</Td><Td>{f.shared.join(', ') || 'none in common; similar trades or results'}</Td>
              <Td className="min-w-[16rem]">{f.lead_title}</Td><Td><Button onClick={() => onOpen(f.lead_id)}>Lead report</Button></Td>
            </tr>
          ))}
        </Table>
      )}
    </Card>
  )
}

function Observations() {
  const q = useData('/observations')
  const [res, setRes] = useState({})
  const check = async (id) => {
    setRes((r) => ({ ...r, [id]: 'loading' }))
    try { const x = await get(`/observations/${id}/review`); setRes((r) => ({ ...r, [id]: x })) } catch (e) { setRes((r) => ({ ...r, [id]: { error: e.message } })) }
  }
  return <Load q={q}>{(obs) => (
    <Card title="Research observations" note="Failed hypotheses kept for further study. Each rule was frozen when kept and is only checked on data it has never seen: new sessions, and the other indices.">
      {obs.length === 0 ? <p className="text-sm text-slate-400">None kept yet. Open a report and choose “Keep as research observation”.</p> : obs.map((o) => {
        const r = res[o.id]
        return (
          <div key={o.id} className="border-t border-slate-700 py-3 first:border-0">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div><p className="text-white">{o.title}</p><p className="text-sm text-slate-400">{o.symbol}, kept {new Date(o.kept).toLocaleDateString('en-IN')}{o.note ? `: ${o.note}` : ''}</p></div>
              <Button onClick={() => check(o.id)} disabled={r === 'loading'}>{r === 'loading' ? 'Checking…' : 'Check on unseen data'}</Button>
            </div>
            {r && r !== 'loading' && (r.error ? <p className="mt-2 text-sm text-red-300">{r.error}</p> : (
              <div className="mt-3"><Table head={['Check', 'Index', 'Period', R('Trades'), R('Before costs'), R('After costs'), R('t')]}>
                {r.checks.map((c) => (
                  <tr key={c.kind + c.symbol}><Td>{c.kind}</Td><Td>{c.symbol}</Td><Td>{c.from ? `${c.from} to ${c.to}` : 'no new sessions yet'}</Td>
                    <Td right>{c.trades || 0}</Td><Td right>{bps(c.gross)}</Td><Td right>{bps(c.net)}</Td><Td right>{c.t == null ? 'n/a' : c.t.toFixed(1)}</Td></tr>
                ))}
              </Table></div>
            ))}
          </div>
        )
      })}
    </Card>
  )}</Load>
}

export function KeepObservation({ id, kept }) {
  const [state, setState] = useState(kept ? 'kept' : 'idle')
  const [note, setNote] = useState('')
  const [error, setError] = useState(null)
  if (state === 'kept') return <p className="text-sm text-slate-300">Kept as a research observation. Its rule is frozen; see Failure analysis to check it on unseen data.</p>
  return (
    <div className="space-y-2">
      <p className="text-sm text-slate-400">Keep this as something to watch. Its rule is frozen as it stands and is only checked on data it has never seen, so it cannot be tuned to fit.</p>
      <div className="flex flex-wrap gap-2">
        <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="Why it is worth watching (optional)" aria-label="Note"
          className="min-w-[16rem] flex-1 rounded-lg border border-slate-600 bg-slate-700 px-3 py-2 text-sm text-white placeholder:text-slate-400" />
        <Button onClick={async () => { setError(null); setState('saving'); try { await post(`/candidates/${id}/observe`, { note }); setState('kept') } catch (e) { setError(e.message); setState('idle') } }}
          disabled={state === 'saving'}>{state === 'saving' ? 'Keeping…' : 'Keep as research observation'}</Button>
      </div>
      {error && <p className="text-sm text-red-300">{error}</p>}
    </div>
  )
}

export function Failures({ job, onOpen }) {
  const q = useData(`/failures${job ? `?job=${job}` : ''}`)
  const [cause, setCause] = useState('all')
  return <Load q={q}>{({ summary: s, items, job: j, symbol }) => !s ? <Empty title="No finished jobs">Failure analysis appears once a discovery job has finished.</Empty> : (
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
      {s.coverage && <Coverage rows={s.coverage} />}
      {s.cost_breakdown && <Costs symbol={symbol} b={s.cost_breakdown} />}
      {s.families?.length > 0 && <Families fams={s.families} onOpen={onOpen} />}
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
      <Observations />
    </div>
  )}</Load>
}
