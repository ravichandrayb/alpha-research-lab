import { useState } from 'react'
import { post, useData } from './api'
import { Badge, Button, Card, Load, Problem, Table, Td, day } from './ui'

const SYMBOLS = ['BANKNIFTY', 'NIFTY', 'FINNIFTY']
const n1 = (x) => (x == null ? 'n/a' : `${x > 0 ? '+' : ''}${x.toFixed(1)}`)
const TONE = { 'Passed the holdout: track it forward in paper trading': 'good', 'Failed on the holdout': 'bad', 'Rejected on development data': 'bad' }

/** Hypotheses written down, with reasons and fixed settings, before their results were seen. */
export default function Registered() {
  const [symbol, setSymbol] = useState('BANKNIFTY')
  const q = useData(`/registered?symbol=${symbol}`)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const act = async (path, body) => {
    setError(null); setBusy(true)
    try { await post(path, body); q.reload() } catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  return (
    <div className="space-y-6">
      <Card title="Registered hypotheses"
        note="Each idea is written down with its reason and fixed settings before any result is seen, then tested once. Every registration counts in the false-discovery correction for good. The holdout is opened once, only for an idea that passes on development data."
        actions={<div className="flex gap-2">
          <select aria-label="Index" value={symbol} onChange={(e) => setSymbol(e.target.value)} className="rounded-md border border-slate-600 bg-slate-900 px-2 text-sm text-white">
            {SYMBOLS.map((s) => <option key={s}>{s}</option>)}
          </select>
          <Button onClick={() => act('/registered/run', { symbol })} disabled={busy}>{busy ? 'Working…' : 'Evaluate all'}</Button>
        </div>}>
        {error && <Problem>{error}</Problem>}
        <Load q={q}>{(d) => <Body d={d} symbol={symbol} busy={busy} register={(key) => act('/registered', { symbol, key })} />}</Load>
      </Card>
    </div>
  )
}

function Body({ d, symbol, busy, register }) {
  const mine = new Set(d.registrations.map((r) => r.key))
  const open = d.catalog.filter((c) => !mine.has(c.key))
  return (
    <div className="space-y-6">
      {d.registrations.length === 0 && <p className="text-sm text-slate-400">Nothing registered for {symbol} yet.</p>}
      {d.registrations.map((r) => <Registration key={r.id} r={r} />)}
      {open.length > 0 && <section>
        <h4 className="mb-2 font-semibold text-white">Not yet registered for {symbol}</h4>
        <ul className="space-y-3">
          {open.map((c) => (
            <li key={c.key} className="rounded-lg border border-slate-700 p-3">
              <div className="flex items-start justify-between gap-4">
                <div><p className="font-medium text-white">{c.title} <span className="text-slate-500">({c.data})</span></p>
                  <p className="mt-1 text-sm text-slate-400">{c.reason}</p>
                  <p className="mt-1 text-xs text-slate-500">Settings, fixed once registered: {JSON.stringify(c.params)}</p></div>
                <Button onClick={() => register(c.key)} disabled={busy}>Register</Button>
              </div>
            </li>
          ))}
        </ul>
      </section>}
    </div>
  )
}

function Registration({ r }) {
  const res = r.result || {}, s = res.development || {}, f = res.forward || {}, h = r.holdout
  return (
    <section className="rounded-lg border border-slate-700 p-4">
      <div className="flex flex-wrap items-center gap-3">
        <h4 className="font-semibold text-white">{r.title}</h4>
        <Badge tone={TONE[res.status] || 'off'}>{res.status || 'Not evaluated yet'}</Badge>
        <span className="text-xs text-slate-500">Registered {day(r.registered_at)}</span>
      </div>
      <p className="mt-2 text-sm text-slate-400">{r.reason}</p>
      <p className="mt-1 text-xs text-slate-500">Settings: {JSON.stringify(r.params)}. Results in {r.unit}.</p>
      {r.periods.excluded && <p className="mt-1 text-xs text-amber-300">Never judged on {r.periods.excluded[0]} to {r.periods.excluded[1]}: the sample this idea came from.</p>}
      {res.status && <>
        <div className="mt-3"><Table head={['Period', 'Dates', { label: 'Trades', right: true }, { label: 'Gross', right: true }, { label: 'Costs', right: true }, { label: 'Net', right: true }, { label: 't', right: true }]}>
          <Row name="Development" dates={r.periods.development} x={s} />
          {h ? <Row name="Holdout" dates={r.periods.holdout} x={h} /> : <tr><Td>Holdout</Td><Td className="text-slate-500" colSpan={6}>Not opened. It is opened once, only for an idea that passes on development.</Td></tr>}
          <Row name="Forward" dates={[r.periods.forward_from, 'now']} x={f} />
        </Table></div>
        <ul className="mt-3 space-y-1 text-sm">
          {Object.entries(res.gates || {}).map(([k, g]) => (
            <li key={k} className="flex items-start gap-2"><Badge tone={g.passed ? 'good' : 'bad'}>{g.passed ? 'Pass' : 'Fail'}</Badge><span className="text-slate-300">{g.detail}</span></li>))}
        </ul>
        {h && <p className="mt-2 text-sm text-slate-400">{h.detail}</p>}
        {s.episodes && <p className="mt-2 text-sm text-slate-400">Volatility episodes (each counts once): {s.episodes.map((e) => `${e.start} to ${e.end}, ${e.trades} trades, ${n1(e.net)}`).join('; ')}</p>}
        {s.drawdown != null && <p className="mt-1 text-sm text-slate-400">Largest drawdown {n1(s.drawdown)}; worst 3 trades in a row {n1(s.worst_3)}{s.tail_ratio ? `; worst loss = ${s.tail_ratio.toFixed(1)} average wins` : ''}.</p>}
        {s.detectable != null && <p className="mt-2 text-sm text-slate-400">Power: these trades could show a net edge of {s.detectable.toFixed(1)} or more. Showing {res.edge_for_power}, the smallest edge worth having (set in advance), would take about {s.needed_for_edge?.toLocaleString('en-IN')} trades.</p>}
        {res.skipped && Object.keys(res.skipped).length > 0 && <p className="mt-1 text-sm text-slate-500">Entries skipped: {Object.entries(res.skipped).map(([k, n]) => `${k} (${n})`).join('; ')}.</p>}
      </>}
    </section>
  )
}

function Row({ name, dates, x }) {
  return (
    <tr><Td className="text-white">{name}</Td><Td className="text-slate-400">{dates[0]} to {dates[1]}</Td><Td right>{x.trades ?? 0}</Td>
      <Td right>{n1(x.gross)}</Td><Td right>{x.cost == null ? 'n/a' : x.cost.toFixed(1)}</Td><Td right>{n1(x.net)}</Td><Td right>{x.t == null ? 'n/a' : x.t.toFixed(2)}</Td></tr>
  )
}
