import { useEffect, useRef } from 'react'
import { X } from 'lucide-react'
import { useData } from './api'
import { Equity, NetBars } from './charts'
import { Diagnosis, KeepObservation } from './Failures'
import { Badge, Button, Load, Stat, Table, Td, bps, day, int, num, pct } from './ui'

const Section = ({ title, children }) => <div className="mt-8"><h4 className="mb-3 font-semibold text-white">{title}</h4>{children}</div>
export const verdict = (h) =>
  h.status === 'accepted' ? <Badge tone="good">Accepted</Badge>
    : h.status === 'held' ? <Badge tone="wait">Held back</Badge> : <Badge tone="bad">Rejected</Badge>

export default function Evidence({ id, onClose }) {
  const q = useData(`/candidates/${id}`)
  const ref = useRef()
  useEffect(() => { ref.current.showModal() }, [])
  return (
    <dialog ref={ref} onClose={onClose} onClick={(e) => e.target === ref.current && ref.current.close()} aria-label="Evidence report"
      className="m-0 ml-auto h-full max-h-none w-full max-w-3xl overflow-y-auto border-l border-slate-600 bg-slate-800 p-0 text-slate-200 backdrop:bg-black/60">
      <div className="p-6">
        <div className="mb-4 flex items-center justify-between">
          <span className="text-sm text-slate-400">Evidence report {id}</span>
          <Button onClick={() => ref.current.close()} aria-label="Close report" className="!px-2"><X className="h-4 w-4" /></Button>
        </div>
        <Load q={q}>{(h) => {
          const e = h.evidence, v = e.validation, failed = e.gates.find((g) => g.passed === false)
          return (
            <>
              <h3 className="text-lg font-semibold text-white">{h.title}</h3>
              <div className="mt-3 flex flex-wrap items-center gap-3">
                {verdict(h)}
                <p className="text-sm text-slate-300">
                  {h.status === 'accepted' ? 'Passed every gate. Eligible for paper trading.'
                    : h.status === 'held' ? 'Passed every gate except the holdout, which was kept closed because a stronger or near-identical candidate went first.'
                      : <>Stopped by “{failed?.name}”. {failed?.detail}</>}
                </p>
              </div>
              <div className="mt-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
                <Stat label="Net per trade" value={bps(v.net)} sub={v.interval?.low != null ? `90% range ${num(v.interval.low, 1)} to ${num(v.interval.high, 1)}` : null} />
                <Stat label="Trades" value={int(v.trades)} sub={`${int(v.days)} days`} />
                <Stat label="Win rate" value={pct(v.win_rate)} />
                <Stat label="Worst drawdown" value={v.max_drawdown == null ? 'n/a' : `${num(v.max_drawdown, 0)} bps`} />
              </div>
              <p className="mt-2 text-sm text-slate-400">Walk-forward validation, after costs.</p>

              {h.diagnosis?.failed && <Section title="Failure analysis"><Diagnosis d={h.diagnosis} /></Section>}
              {h.status === 'rejected' && <Section title="Research observation"><KeepObservation id={h.id} kept={h.observation} /></Section>}
              <Section title="Gates">
                <ol className="divide-y divide-slate-700">
                  {e.gates.map((g) => (
                    <li key={g.key} className="grid gap-1 py-2.5 sm:grid-cols-[1fr_1.4fr_auto] sm:gap-4">
                      <span className="text-white">{g.name}</span>
                      <span className="text-sm text-slate-400">{g.detail}</span>
                      <span>{g.passed === null ? <Badge>Not opened</Badge> : g.passed ? <Badge tone="good">Pass</Badge> : <Badge tone="bad">Fail</Badge>}</span>
                    </li>
                  ))}
                </ol>
              </Section>
              {e.equity?.length > 1 && <Section title="Out-of-sample results"><Equity points={e.equity} /></Section>}
              <Section title="Walk-forward steps">
                <Table head={['Tested on', { label: 'Trades', right: true }, { label: 'Net per trade', right: true }]}>
                  {e.wf_folds.map((f) => <tr key={f.from}><Td>{day(f.from)} to {day(f.to)}</Td><Td right>{f.trades}</Td><Td right>{bps(f.net)}</Td></tr>)}
                </Table>
              </Section>
              {e.regimes?.length > 0 && (
                <Section title="By market regime">
                  <Table head={['Regime', { label: 'Trades', right: true }, { label: 'Net per trade', right: true }]}>
                    {e.regimes.map((r) => <tr key={r.regime}><Td>{r.regime}</Td><Td right>{r.trades}</Td><Td right>{bps(r.net)}</Td></tr>)}
                  </Table>
                </Section>
              )}
              {e.months?.length > 1 && <Section title="Net result by month"><NetBars data={e.months.map((m) => ({ ...m, month: m.month.slice(2) }))} x="month" label="Net" /></Section>}
              <Section title="How it was found">
                <p className="max-w-prose text-sm text-slate-300">
                  Proposed by the {h.engine} engine, one of {int(h.discovery.trials)} hypotheses tried. In the discovery period the condition held on {int(h.discovery.rows)} bars
                  over {int(h.discovery.days)} days, with an average move of {bps(h.discovery.gross)} before costs and {bps(h.discovery.net)} after.
                </p>
              </Section>
            </>
          )
        }}</Load>
      </div>
    </dialog>
  )
}
