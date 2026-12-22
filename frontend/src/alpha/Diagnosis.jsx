import { useState } from 'react'
import { post, useData } from './api'
import { Badge, Button, Card, Load, Problem, Table, Td, bps, int } from './ui'

const R = (label) => ({ label, right: true })
const pc = (x) => (x == null ? 'n/a' : `${Math.round(x * 100)}%`)
const t1 = (x) => (x == null ? 'n/a' : x.toFixed(1))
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
  const f = d.families, c = d.costs, s = d.stability, u = d.dedup, v = d.coverage, b = d.rebuild, g = d.regimes, p = d.power
  const months = f.months.slice(-12)
  return (
    <div className="space-y-8">
      <ul className="list-disc space-y-1 pl-5 text-sm text-slate-200">{d.headline.map((x) => <li key={x}>{x}</li>)}</ul>

      {b && <section>
        <h4 className="mb-1 font-semibold text-white">Families: as recorded, then rebuilt</h4>
        <ul className="mb-3 space-y-1 text-sm">
          {u.checks.map((x) => <li key={x.check} className="flex items-start gap-2"><Badge tone={x.passed ? 'good' : 'bad'}>{x.passed ? 'Pass' : 'Fail'}</Badge><span className="text-slate-300">{x.check}{x.detail ? `: ${x.detail}` : ''}</span></li>)}
        </ul>
        <p className="text-sm text-slate-300">Rebuilt with the corrected rule: {b.rebuilt_families} families (the job recorded {b.recorded_families}). Every member is directly similar to its lead, and everything below uses these families. {b.fdr_passed} of {b.fdr.length} leads pass the family-level false-discovery test.</p>
        {b.moved.length > 0 && <p className="mt-1 text-sm text-slate-400">Changed family: {b.moved.map((m) => `#${m.id} (was under #${m.recorded_lead}, now ${m.rebuilt_lead === m.id ? 'its own lead' : `under #${m.rebuilt_lead}`})`).join(', ')}</p>}
        {b.transitive.length > 0 && <p className="mt-1 text-sm text-slate-400">Similar only through a variant, so kept apart: {b.transitive.slice(0, 10).map((x) => `#${x.id} to family ${x.family}`).join(', ')}</p>}
      </section>}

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

      {g && <section>
        <h4 className="mb-1 font-semibold text-white">Is it the market, not the pattern?</h4>
        <p className="mb-3 text-sm text-slate-400">Each month's index return, volatility and kind (trending when the net move is at least {Math.round(g.trend_threshold * 100)}% of the distance travelled day to day). Grey months are discovery.
          {g.corr_raw != null && ` Families' monthly results correlate ${g.corr_raw.toFixed(2)}; after removing the market's monthly return and volatility, ${g.corr_adjusted == null ? 'n/a' : g.corr_adjusted.toFixed(2)}.`}</p>
        <Table head={['Month', R('Return'), R('Volatility'), 'Kind', R('Families positive')]}>
          {g.months.map((m) => (
            <tr key={m.month} className={m.period === 'discovery' ? 'text-slate-500' : ''}><Td>{m.month}</Td><Td right>{(m.return * 100).toFixed(1)}%</Td>
              <Td right>{Math.round(m.vol * 100)}%</Td><Td>{m.kind}</Td><Td right>{m.families_positive} of {m.families_trading}</Td></tr>
          ))}
        </Table>
        <div className="mt-3"><Table head={['Family', R('Gross'), R('t'), R('vs drift'), R('t'), R('vs time of day'), R('t')]}>
          {g.leads.map((r) => (
            <tr key={r.family}><Td>{r.family}</Td><Td right>{bps(r.gross)}</Td><Td right>{t1(r.gross_t)}</Td><Td right>{bps(r.vs_drift)}</Td>
              <Td right>{t1(r.vs_drift_t)}</Td><Td right>{bps(r.vs_time_of_day)}</Td><Td right>{t1(r.vs_time_of_day_t)}</Td></tr>
          ))}
        </Table></div>
        <p className="mt-2 text-sm text-slate-400">vs drift: each trade less the average same-direction return of every bar that month. vs time of day: less that of every bar in the same half hour.</p>
      </section>}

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

      {p && <section>
        <h4 className="mb-1 font-semibold text-white">How much more data would it take?</h4>
        <p className="mb-3 text-sm text-slate-400">Trades needed to show a {p.edge.toFixed(1)} bps edge before costs (break-even at the current cost assumption) with 80% power, one-sided at {p.alpha.toFixed(4)} (the false-discovery level over {p.families} families), using each lead's own variability. Further trades must come from data no research has used, never the holdout.</p>
        <Table head={['Family', R('Trades'), R('Std dev'), R('Detectable edge'), R('Needed'), R('More'), R('Sessions'), 'Verdict']}>
          {p.leads.map((r) => (
            <tr key={r.family}><Td>{r.family}</Td><Td right>{r.trades}</Td><Td right>{t1(r.sd)}</Td><Td right>{bps(r.detectable)}</Td>
              <Td right>{r.needed ?? 'n/a'}</Td><Td right>{r.more_trades ?? ''}</Td><Td right>{r.more_sessions ?? ''}</Td><Td>{r.verdict || 'Too few trades to estimate'}</Td></tr>
          ))}
        </Table>
      </section>}

      <section>
        <h4 className="mb-1 font-semibold text-white">3. Changing expectancy, or too few observations?</h4>
        <p className="mb-3 text-sm text-slate-400">Validation split into five blocks. Changing expectancy: block averages differ by more than their own noise (Cochran's Q, p below 0.10). Too imprecise: stable, but the 90% range of the average is wider than the cost of a trade.</p>
        <Table head={['Finding', R('Candidates')]}>
          {Object.entries(s.summary).sort((a, b) => b[1] - a[1]).map(([k, n]) => <tr key={k}><Td className="text-white">{k}</Td><Td right>{n}</Td></tr>)}
        </Table>
      </section>

      <section>
        <h4 className="mb-1 font-semibold text-white">4. Do the variants add anything?</h4>
        <p className="mb-3 text-sm text-slate-400">Four separate questions, on validation data before costs. Alone: all its trades. Own trades: only those its lead does not take. Beyond lead: its daily result not explained by the lead's. q: false-discovery rate for that across all variants. Independent ideas: {u.independent_ideas}.</p>
        {u.variants.length > 0 && <Table head={['Family', 'Variant', R('Alone'), R('t'), R('Own trades'), R('Own gross'), R('t'), R('Beyond lead'), R('t'), R('q'), 'Verdict']}>
          {u.variants.map((r) => (
            <tr key={r.variant_id}><Td>{r.family}</Td><Td>#{r.variant_id} vs #{r.lead_id}</Td><Td right>{bps(r.standalone)}</Td><Td right>{t1(r.standalone_t)}</Td>
              <Td right>{r.own_trades ?? r.own_trades_validation}</Td><Td right>{bps(r.own ?? r.own_gross_validation)}</Td><Td right>{t1(r.own_t)}</Td>
              <Td right>{bps(r.beyond)}</Td><Td right>{t1(r.beyond_t)}</Td><Td right>{r.beyond_q == null ? 'n/a' : r.beyond_q.toFixed(2)}</Td><Td>{r.verdict}</Td></tr>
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
          {v.short_sessions.slice(0, 10).map((x) => <li key={x.day} className="text-slate-400">Short session {x.day}: {x.bars} bars{x.special ? ', a special session (such as Muhurat trading), not missing data' : ''}</li>)}
          {(v.jumps || []).slice(0, 8).map((j) => <li key={j.ts} className="text-slate-400">Jump {j.ts}: futures {j.futures_bps.toFixed(0)} bps, index {j.spot_bps == null ? 'n/a' : j.spot_bps.toFixed(0)} bps. {j.verdict}.</li>)}
        </ul>
      </section>
    </div>
  )
}
