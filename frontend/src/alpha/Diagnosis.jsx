import { useState } from 'react'
import { post, useData } from './api'
import { Badge, Button, Card, Load, Problem, Table, Td, bps, int } from './ui'

const R = (label) => ({ label, right: true })
const pc = (x) => (x == null ? 'n/a' : `${Math.round(x * 100)}%`)
const VERDICT = { 'Repeatable before costs': 'good', 'Episodic: most before-cost profit from two months': 'warn' }

export default function Diagnosis({ job }) {
  const q = useData(job ? `/jobs/${job}/diagnosis` : null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)
  const [d, setD] = useState(null)
  const shown = d || q.data
  const go = async () => {
    setError(null); setRunning(true)
    try { setD(await post(`/jobs/${job}/diagnosis`)) } catch (e) { setError(e.message) } finally { setRunning(false) }
  }
  return (
    <Card title="Research diagnosis" note="Investigates why this job's candidates failed, using only its discovery and validation data. The holdout is never opened."
      actions={<Button onClick={go} disabled={running || !job}>{running ? 'Diagnosing…' : shown ? 'Run again' : 'Run diagnosis'}</Button>}>
      {error && <Problem>{error}</Problem>}
      {!shown ? <p className="text-sm text-slate-400">Not run yet for this job. It takes a few seconds to a minute.</p> : <Report d={shown} />}
    </Card>
  )
}

function Report({ d }) {
  const f = d.families, c = d.costs, s = d.stability, u = d.dedup, v = d.coverage
  const months = f.months.slice(-12)
  return (
    <div className="space-y-8">
      <ul className="list-disc space-y-1 pl-5 text-sm text-slate-200">{d.headline.map((x) => <li key={x}>{x}</li>)}</ul>

      <section>
        <h4 className="mb-1 font-semibold text-white">1. Does any family earn before costs repeatedly?</h4>
        <p className="mb-3 text-sm text-slate-400">Before costs, on validation data. Months +: share of validation months with 5 or more trades that were positive. Top 2: share of all before-cost profit from the best two months.
          {f.mean_correlation != null && ` Families' monthly results correlate ${f.mean_correlation >= 0 ? '+' : ''}${f.mean_correlation.toFixed(2)} on average, so they ${f.mean_correlation > .5 ? 'mostly earn in the same episodes' : 'mostly earn at different times'}.`}</p>
        <Table head={['Family', R('Trades'), R('Gross'), R('t'), R('Months +'), R('Top 2'), 'Verdict', ...months.map((m) => R(m.slice(2)))]}>
          {f.families.map((r) => (
            <tr key={r.family}>
              <Td className="text-white">{r.family}</Td><Td right>{r.validation_trades}</Td><Td right>{bps(r.validation_gross)}</Td>
              <Td right>{r.validation_t == null ? 'n/a' : r.validation_t.toFixed(1)}</Td><Td right>{pc(r.months_positive)}</Td><Td right>{pc(r.top2_share)}</Td>
              <Td><Badge tone={VERDICT[r.verdict] || 'off'}>{r.verdict}</Badge></Td>
              {months.map((m) => {
                const x = r.by_month[m]
                return <Td key={m} right className={x?.period === 'discovery' ? 'text-slate-500' : ''}>{x ? String(Math.round(x.gross) || 0) : ''}</Td>
              })}
            </tr>
          ))}
        </Table>
        <p className="mt-2 text-sm text-slate-400">Monthly columns: average before-cost bps per trade. Grey months are in-sample (discovery).</p>
      </section>

      <section>
        <h4 className="mb-1 font-semibold text-white">2. Do costs explain the losses?</h4>
        <Table head={['Cost case', R('Cost'), R('Average net'), R('Leads positive'), 'Note']}>
          {c.cases.map((x) => (
            <tr key={x.case}><Td className="text-white">{x.case}</Td><Td right>{x.cost == null ? 'n/a' : x.cost.toFixed(2)}</Td><Td right>{bps(x.average_net)}</Td>
              <Td right>{x.leads_positive == null ? '' : `${x.leads_positive} of ${c.leads.length}`}</Td><Td className="text-slate-400">{x.note}</Td></tr>
          ))}
        </Table>
        <p className="mt-2 text-sm text-slate-400">Family leads average {bps(c.average_gross)} before any cost. The lowest case is a sensitivity check, not evidence that a strategy is viable.</p>
        <div className="mt-3"><Table head={['Family', R('Trades'), R('Gross'), R('Fixed'), R('Entry'), R('Exit'), R('Flipped by cost'), R('Entries in first 30 min')]}>
          {c.leads.map((r) => (
            <tr key={r.family}><Td>{r.family}</Td><Td right>{r.trades}</Td><Td right>{bps(r.gross)}</Td><Td right>{r.fixed.toFixed(2)}</Td>
              <Td right>{r.entry_half.toFixed(2)}</Td><Td right>{r.exit_half.toFixed(2)}</Td><Td right>{pc(r.flipped_by_cost)}</Td><Td right>{pc(r.entries_first_30m)}</Td></tr>
          ))}
        </Table></div>
      </section>

      <section>
        <h4 className="mb-1 font-semibold text-white">3. Changing expectancy, or too few observations?</h4>
        <p className="mb-3 text-sm text-slate-400">Validation split into five blocks. Changing expectancy: block averages differ by more than their own noise (Cochran's Q, p below 0.10). Too imprecise: stable, but the 90% range of the average is wider than the cost of a trade.</p>
        <Table head={['Finding', R('Candidates')]}>
          {Object.entries(s.summary).sort((a, b) => b[1] - a[1]).map(([k, n]) => <tr key={k}><Td className="text-white">{k}</Td><Td right>{n}</Td></tr>)}
        </Table>
      </section>

      <section>
        <h4 className="mb-1 font-semibold text-white">4. Are the variants genuinely different?</h4>
        <ul className="mb-3 space-y-1 text-sm">
          {u.checks.map((x) => <li key={x.check} className="flex items-start gap-2"><Badge tone={x.passed ? 'good' : 'bad'}>{x.passed ? 'Pass' : 'Fail'}</Badge><span className="text-slate-300">{x.check}{x.detail ? `: ${x.detail}` : ''}</span></li>)}
        </ul>
        <p className="mb-3 text-sm text-slate-300">{u.duplicates} variants add nothing beyond their lead; {u.distinct} earn significantly on trades of their own out of sample. Independent ideas, counting those: {u.independent_ideas}.</p>
        {u.variants.length > 0 && <Table head={['Family', 'Variant', R('Same conditions'), R('Same entries'), R('Result correlation'), R('Own trades (validation)'), R('Own gross'), 'Verdict']}>
          {u.variants.map((r) => (
            <tr key={r.variant_id}><Td>{r.family}</Td><Td>#{r.variant_id} vs #{r.lead_id}</Td><Td right>{pc(r.conditions)}</Td><Td right>{pc(r.overlap)}</Td>
              <Td right>{r.correlation.toFixed(2)}</Td><Td right>{r.own_trades_validation}</Td><Td right>{bps(r.own_gross_validation)}</Td><Td>{r.verdict}</Td></tr>
          ))}
        </Table>}
      </section>

      <section>
        <h4 className="mb-1 font-semibold text-white">5. Is the data complete?</h4>
        <ul className="space-y-1 text-sm text-slate-300">
          <li>{int(v.full_sessions)} of {int(v.sessions)} sessions complete; {v.short_count} short; {v.gap_count} with gaps inside; about {int(v.missing_bars)} bars missing.</li>
          <li>Spot missing on {int(v.spot_missing_bars)} bars; related index missing on {v.peer_missing_count} days; {int(v.zero_volume_bars)} bars with no volume.</li>
          <li>{v.rolls.length} contract rolls; no trade spans a roll or a session boundary. {v.outlier_count} price jumps over 8 standard deviations.</li>
          <li>Lead signals lost to missing bars: {v.signals_lost_to_gaps}.</li>
          {v.short_sessions.length > 0 && <li className="text-slate-400">Short sessions: {v.short_sessions.slice(0, 10).map((x) => `${x.day} (${x.bars})`).join(', ')}</li>}
        </ul>
      </section>
    </div>
  )
}
