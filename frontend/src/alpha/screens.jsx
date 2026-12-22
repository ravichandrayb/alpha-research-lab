import { useState } from 'react'
import { post, useData } from './api'
import { Cusum, Lags } from './charts'
import { verdict } from './Evidence'
import { Badge, Button, Card, Empty, Load, Problem, Stat, Table, Td, bps, day, int, num, pct, rupees, time } from './ui'

const STATUS = { queued: ['wait', 'Waiting'], running: ['wait', 'Running'], done: ['good', 'Finished'], failed: ['bad', 'Failed'] }
const PAPER = { approved: ['wait', 'Ready'], paper: ['good', 'Paper trading'], suspended: ['bad', 'Suspended'], retired: ['off', 'Retired'] }
const ENGINE = { statistical: 'Statistical', refinement: 'Stepwise refinement', clustering: 'Market states', nonlinear: 'Tree models', timeseries: 'Time series', question: 'Your question' }
const R = (label) => ({ label, right: true })

const Funnel = ({ steps }) => {
  // Log scale: the counts run from hundreds of thousands down to one or none.
  const top = Math.log10(steps[0].count + 1)
  return (
    <ol className="space-y-2">
      {steps.map((s) => (
        <li key={s.stage} className="grid grid-cols-[minmax(0,1fr)_5rem] items-center gap-x-3 sm:grid-cols-[14rem_1fr_5rem]">
          <span className="text-sm text-slate-300">{s.stage}</span>
          <span className="order-3 col-span-2 h-2 rounded bg-slate-700 sm:order-none sm:col-span-1">
            <span className="block h-2 rounded bg-[#338ced]" style={{ width: `${(Math.log10(s.count + 1) / top) * 100}%` }} />
          </span>
          <span className="text-right font-semibold tabular-nums text-white">{int(s.count)}</span>
        </li>
      ))}
    </ol>
  )
}

export function Jobs({ status, onJob }) {
  const q = useData('/jobs', 2500)
  const [symbol, setSymbol] = useState('BANKNIFTY')
  const [error, setError] = useState(null)
  const [sending, setSending] = useState(false)
  const busy = q.data?.some((j) => ['queued', 'running'].includes(j.status))
  const run = async () => {
    setError(null); setSending(true)
    try { await post('/jobs', { symbol }); await q.reload() } catch (e) { setError(e.message) } finally { setSending(false) }
  }
  const stored = status.coverage
  const name = Object.fromEntries(status.gates.map((g) => [g.key, g.name]))
  return (
    <div className="space-y-6">
      <Card title="Start a discovery job" note="Searches the first half of your history, then tests survivors on data the search never saw.">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-sm text-slate-300">Index
            <select value={symbol} onChange={(e) => setSymbol(e.target.value)} className="mt-1 block rounded-lg border border-slate-600 bg-slate-700 px-3 py-2 text-white">
              {status.symbols.map((s) => <option key={s}>{s}</option>)}
            </select>
          </label>
          <Button kind="main" onClick={run} disabled={busy || sending || !stored.length}>{busy ? 'Job running…' : 'Start discovery'}</Button>
        </div>
        {error && <div className="mt-4"><Problem>{error}</Problem></div>}
        <div className="mt-5">
          {stored.length ? (
            <Table head={['Stored data', 'Type', R('Rows'), 'Period']}>
              {stored.map((c) => <tr key={c.symbol + c.kind}><Td className="text-white">{c.symbol}</Td><Td>{{ FUT: 'Futures', SPOT: 'Spot', OPTIONS: 'Option quotes' }[c.kind]}</Td><Td right>{int(c.rows)}</Td><Td>{day(c.from)} to {day(c.to)}</Td></tr>)}
            </Table>
          ) : <p className="text-sm text-slate-400">No market data is stored yet. Import history or run the collector; the README shows both.</p>}
        </div>
      </Card>
      <Load q={q}>{(jobs) => jobs.length === 0 ? <Empty title="No jobs yet">Start one above. A run takes about a minute or two.</Empty> : jobs.map((j) => {
        const s = j.summary
        return (
          <Card key={j.id} title={`Job ${j.id}: ${j.symbol}`} note={`Started ${time(j.created_at)}`}
            actions={<div className="flex items-center gap-3"><Badge tone={STATUS[j.status][0]}>{STATUS[j.status][1]}</Badge>
              {j.status === 'done' && <Button onClick={() => onJob(j.id)}>See candidates</Button>}</div>}>
            {['queued', 'running'].includes(j.status) && (
              <div>
                <p className="mb-2 text-sm text-slate-300">{j.stage}</p>
                <div role="progressbar" aria-valuenow={Math.round(j.progress * 100)} aria-valuemin={0} aria-valuemax={100} aria-label={j.stage} className="h-2 rounded bg-slate-700">
                  <div className="h-2 rounded bg-emerald-400" style={{ width: `${j.progress * 100}%` }} />
                </div>
              </div>
            )}
            {j.error && <Problem>{j.error}</Problem>}
            {s.funnel && (
              <>
                <Funnel steps={s.funnel} />
                <dl className="mt-5 grid gap-x-8 gap-y-1 text-sm text-slate-400 sm:grid-cols-2">
                  <div>Characteristics: {s.features}{s.dropped_for_lookahead.length ? `, ${s.dropped_for_lookahead.length} dropped for look-ahead` : ', none used future data'}</div>
                  <div>Cost charged per round trip: {num(s.cost_bps, 1)} bps</div>
                  {Object.entries(s.periods).map(([k, [a, b, n]]) => <div key={k} className="first-letter:uppercase">{k}: {day(a)} to {day(b)} ({n} sessions)</div>)}
                  <div>Rejected at: {Object.entries(s.failed_at).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${name[k]} (${n})`).join(', ') || 'none'}</div>
                </dl>
              </>
            )}
          </Card>
        )
      })}</Load>
    </div>
  )
}

export function Patterns({ job }) {
  const q = useData(`/patterns${job ? `?job=${job}` : ''}`)
  return <Load q={q}>{({ items }) => items.length === 0 ? <Empty title="No patterns yet">Patterns appear once a discovery job has run.</Empty> : (
    <div className="grid gap-6 lg:grid-cols-2">
      {[...items].sort((a, b) => (b.engine === 'question') - (a.engine === 'question')).map(({ id, engine, title, detail, data: d }) => (
        <Card key={id} title={title} note={detail} className={d.answers || d.states ? 'lg:col-span-2' : ''} actions={<span className="text-sm text-slate-400">{ENGINE[engine]}</span>}>
          {d.answers && (
            <Table head={['Market condition', R('Next'), R('Cases'), R('Average move'), 'Outcome']}>
              {d.answers.map((a) => <tr key={a.condition + a.minutes}><Td className="text-white">{a.condition}</Td><Td right>{a.minutes} min</Td><Td right>{int(a.cases)}</Td><Td right>{bps(a.mean_bps)}</Td><Td>{a.verdict}</Td></tr>)}
            </Table>
          )}
          {d.states && (
            <Table head={['State', 'Typical signs', R('Share of time'), R('Lasts'), R('Average move'), R('Spread of moves')]}>
              {d.states.map((s) => <tr key={s.state}><Td className="text-white">{s.state}</Td><Td>{s.looks_like.join(', ')}</Td><Td right>{pct(s.share)}</Td><Td right>{Math.round(s.bars_in_a_row * 5)} min</Td><Td right>{bps(s.mean_bps)}</Td><Td right>{num(s.volatility_bps, 0)} bps</Td></tr>)}
            </Table>
          )}
          {d.lags && <><Lags data={d.lags} band={d.band} /><p className="text-sm text-slate-400">Bars inside the dashed lines are within what chance alone would produce.</p></>}
          {d.features && <Table head={['Characteristic', 'Module', R('Information')]}>{d.features.map((f) => <tr key={f.name}><Td className="text-white">{f.name}</Td><Td>{f.module}</Td><Td right>{num(f.score, 3)}</Td></tr>)}</Table>}
          {d.pairs && <Table head={['Characteristic', 'Combined with', R('Times')]}>{d.pairs.map((p) => <tr key={p.a + p.b}><Td className="text-white">{p.a}</Td><Td>{p.b}</Td><Td right>{p.count}</Td></tr>)}</Table>}
          {d.steps && <Table head={['Conditions combined', R('Starting points kept'), R('Combinations tried')]}>{d.steps.map((p) => <tr key={p.step}><Td className="text-white">{p.step}</Td><Td right>{p.kept}</Td><Td right>{int(p.tried)}</Td></tr>)}</Table>}
          {d.recent && <p className="text-sm text-slate-300">Most recent: {d.recent.map(time).join('; ')}</p>}
        </Card>
      ))}
    </div>
  )}</Load>
}

export function Candidates({ job, onOpen }) {
  const q = useData(`/candidates${job ? `?job=${job}` : ''}`)
  const [show, setShow] = useState('all')
  return <Load q={q}>{({ items, job: j }) => items.length === 0 ? <Empty title="No candidates yet">Run a discovery job first. If one has finished, nothing occurred often enough to test.</Empty> : (
    <Card title={`Candidates from job ${j}`} note="Everything that reached validation, whether it passed or not. Open a report to see exactly why."
      actions={<label className="text-sm text-slate-300">Show <select value={show} onChange={(e) => setShow(e.target.value)} className="ml-1 rounded border border-slate-600 bg-slate-700 px-2 py-1 text-white">
        <option value="all">All ({items.length})</option><option value="passed">Accepted or held back</option><option value="question">Your questions</option></select></label>}>
      <Table head={['Hypothesis', 'Found by', R('Gates passed'), R('Trades'), R('Before costs'), R('After costs'), 'Verdict', '']}>
        {items.filter((h) => show === 'all' || (show === 'passed' ? h.status !== 'rejected' : h.engine === 'question')).map((h) => (
          <tr key={h.id}>
            <Td className="min-w-[18rem] text-white">{h.title}</Td><Td className="whitespace-nowrap">{ENGINE[h.engine]}</Td><Td right>{h.passed} of {h.gates.length}</Td>
            <Td right>{int(h.validation.trades)}</Td><Td right>{bps(h.validation.gross)}</Td><Td right>{bps(h.validation.net)}</Td><Td>{verdict(h)}</Td>
            <Td><Button onClick={() => onOpen(h.id)} aria-label={`Open report: ${h.title}`}>Report</Button></Td>
          </tr>
        ))}
      </Table>
    </Card>
  )}</Load>
}

export function Validation({ job, status, onOpen }) {
  const q = useData(`/candidates${job ? `?job=${job}` : ''}`)
  return <Load q={q}>{({ items }) => items.length === 0 ? <Empty title="Nothing validated yet">Out-of-sample results appear once a discovery job has run.</Empty> : (
    <div className="space-y-6">
      <Card title="Where candidates fail" note="Each candidate is judged on every gate. The holdout opens only for those that pass all the others.">
        <Table head={['Gate', R('Passed'), R('Failed'), R('Not opened')]}>
          {status.gates.map((g) => {
            const r = items.map((h) => h.gates.find((x) => x.key === g.key).passed)
            return <tr key={g.key}><Td className="text-white">{g.name}</Td><Td right>{r.filter((x) => x === true).length}</Td><Td right>{r.filter((x) => x === false).length}</Td><Td right>{r.filter((x) => x === null).length || ''}</Td></tr>
          })}
        </Table>
      </Card>
      <Card title="Out-of-sample results" note={`Walk-forward validation, after costs. ${status.holdout_looks} hypotheses have been shown holdout data so far; each one raises the bar for the next.`}>
        <Table head={['Hypothesis', R('Trades'), R('Net per trade'), R('90% range'), R('t-statistic'), R('Win rate'), '']}>
          {[...items].sort((a, b) => (b.validation.t ?? -99) - (a.validation.t ?? -99)).slice(0, 20).map((h) => {
            const v = h.validation
            return <tr key={h.id}><Td className="min-w-[18rem] text-white">{h.title}</Td><Td right>{v.trades}</Td><Td right>{bps(v.net)}</Td>
              <Td right>{v.interval?.low != null ? `${num(v.interval.low, 1)} to ${num(v.interval.high, 1)}` : 'n/a'}</Td><Td right>{num(v.t, 1)}</Td><Td right>{pct(v.win_rate)}</Td>
              <Td><Button onClick={() => onOpen(h.id)} aria-label={`Open report: ${h.title}`}>Report</Button></Td></tr>
          })}
        </Table>
      </Card>
    </div>
  )}</Load>
}

const spread = (r) => !r ? 'No quotes stored' : r.trades === 0 ? 'No usable quotes' : `${rupees(r.net_rupees)} per lot${r.passed ? '' : ' (failed)'}`

export function Ranking({ onOpen }) {
  const q = useData('/strategies', 15000)
  const [error, setError] = useState(null)
  const start = async (id, structure) => {
    setError(null)
    try { await post(`/strategies/${id}/paper/start`, { structure }); await q.reload() } catch (e) { setError(e.message) }
  }
  return <Load q={q}>{(all) => {
    const rows = all.filter((s) => s.status !== 'retired')
    return rows.length === 0 ? <Empty title="No approved strategies">Most runs approve nothing, and that is the system working. A strategy appears here only after passing all twelve gates.</Empty> : (
      <div className="space-y-4">
        {error && <Problem>{error}</Problem>}
        <Card title="Approved strategies" note="Ranked by robust expectancy: the pessimistic end of the out-of-sample estimate, times how often it trades.">
          <Table head={[R('Rank'), 'Strategy', R('Robust, per session'), R('Expected per trade'), R('Trades per session'), 'As option spread', 'Status', '']}>
            {rows.map((s, i) => (
              <tr key={s.id}>
                <Td right>{i + 1}</Td><Td className="min-w-[16rem] text-white">{s.title}<div className="text-slate-400">{s.symbol}, version {s.version}</div></Td>
                <Td right>{bps(s.score)}</Td><Td right>{bps(s.expectancy.net)}</Td><Td right>{num(s.expectancy.trades_per_session)}</Td>
                <Td className="whitespace-nowrap">Credit: {spread(s.spread_replay.credit_spread)}<br />Debit: {spread(s.spread_replay.debit_spread)}</Td>
                <Td><Badge tone={PAPER[s.status][0]}>{PAPER[s.status][1]}</Badge></Td>
                <Td><div className="flex flex-col gap-2">
                  <Button onClick={() => onOpen(s.hypothesis_id)}>Report</Button>
                  {s.status === 'approved' && !s.synthetic && <Button kind="main" onClick={() => start(s.id, 'futures')}>Start paper trading</Button>}
                  {s.status === 'approved' && !s.synthetic && ['credit_spread', 'debit_spread'].filter((k) => s.spread_replay[k]?.passed).map((k) => (
                    <Button key={k} onClick={() => start(s.id, k)}>Paper trade as {k.replace('_', ' ')}</Button>))}
                </div></Td>
              </tr>
            ))}
          </Table>
        </Card>
      </div>
    )
  }}</Load>
}

const DECAY = { healthy: ['good', 'Healthy'], watch: ['warn', 'Watch'], decayed: ['bad', 'Decayed'], collecting: ['wait', 'Collecting'] }
export function Decay() {
  const q = useData('/strategies', 15000)
  return <Load q={q}>{(all) => {
    const rows = all.filter((s) => s.paper_from)
    return rows.length === 0 ? <Empty title="Nothing to monitor yet">Once a strategy is paper trading, this screen compares its results with what was validated and suspends it if the edge is gone.</Empty> : (
      <div className="grid gap-6 lg:grid-cols-2">
        {rows.map((s) => {
          const d = s.decay || {}, st = DECAY[d.status || 'collecting']
          return (
            <Card key={s.id} title={s.title} note={d.reason || 'No paper trades have closed yet.'} actions={<Badge tone={st[0]}>{st[1]}</Badge>}>
              <div className="mb-4 grid grid-cols-3 gap-4">
                <Stat label="Validated" value={bps(d.expected ?? s.expectancy.net)} /><Stat label="Paper" value={bps(d.live)} sub={`${d.trades ?? 0} trades`} /><Stat label="Last 20" value={bps(d.recent)} />
              </div>
              {d.cusum?.length > 1 && <><p className="text-sm text-slate-300">Evidence that the edge has gone</p><Cusum path={d.cusum} warn={d.warn} alarm={d.alarm} /></>}
            </Card>
          )
        })}
      </div>
    )
  }}</Load>
}

const ACTION = { BUY: 'text-emerald-300', SELL: 'text-red-300', HOLD: 'text-slate-200' }
export function Paper() {
  const q = useData('/strategies', 5000)
  const [open, setOpen] = useState(null)
  const [error, setError] = useState(null)
  const stop = async (s) => {
    if (!window.confirm('Stop this strategy for good? Its record is kept, but it cannot be restarted.')) return
    try { await post(`/strategies/${s.id}/paper/stop`); await q.reload() } catch (e) { setError(e.message) }
  }
  return <Load q={q}>{(all) => {
    const rows = all.filter((s) => s.paper_from)
    return rows.length === 0 ? <Empty title="No paper trading yet">Start an approved strategy from Strategy ranking. No order is ever sent to a broker.</Empty> : (
      <div className="space-y-6">
        {error && <Problem>{error}</Problem>}
        {rows.map((s) => (
          <Card key={s.id} title={s.title} note={`${s.symbol}, ${s.structure === 'futures' ? 'one futures lot' : s.structure.replace('_', ' ')}, since ${day(s.paper_from)}`}
            actions={<div className="flex items-center gap-3"><Badge tone={PAPER[s.status][0]}>{PAPER[s.status][1]}</Badge>{['paper', 'suspended'].includes(s.status) && <Button onClick={() => stop(s)}>Stop</Button>}</div>}>
            <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
              <div className="col-span-2 md:col-span-1"><div className="text-sm text-slate-400">Signal now</div><div className={`text-xl font-semibold ${ACTION[s.signal.action]}`}>{s.signal.action}</div></div>
              <Stat label="Closed trades" value={int(s.paper.closed)} sub={s.paper.open ? '1 open or pending' : null} />
              <Stat label="Net per trade" value={bps(s.paper.net_bps)} sub={`validated ${bps(s.expectancy.net)}`} />
              <Stat label="Win rate" value={pct(s.paper.win_rate)} />
              <Stat label="Paper result" value={rupees(s.paper.net_rupees)} sub="after charges" />
            </div>
            <p className="mt-3 text-sm text-slate-400">{s.signal.reason}</p>
            <Button className="mt-4" aria-expanded={open === s.id} onClick={() => setOpen(open === s.id ? null : s.id)}>{open === s.id ? 'Hide trades' : 'Show trades'}</Button>
            {open === s.id && <Positions id={s.id} />}
          </Card>
        ))}
      </div>
    )
  }}</Load>
}

function Positions({ id }) {
  const q = useData(`/strategies/${id}/positions`)
  return <div className="mt-4 max-h-96 overflow-y-auto"><Load q={q}>{(rows) => rows.length === 0 ? <p className="text-sm text-slate-400">No trades yet.</p> : (
    <Table head={['Side', 'Entered', R('Price'), 'Left', R('Price'), R('Net'), R('Result'), 'Note']}>
      {rows.map((p) => <tr key={p.id}><Td>{p.direction > 0 ? 'Long' : 'Short'}</Td><Td className="whitespace-nowrap">{p.entry_ts ? time(p.entry_ts) : p.status}</Td><Td right>{num(p.entry_price)}</Td>
        <Td className="whitespace-nowrap">{p.exit_ts ? time(p.exit_ts) : p.status}</Td><Td right>{num(p.exit_price)}</Td><Td right>{bps(p.net_bps)}</Td><Td right>{rupees(p.net_rupees)}</Td>
        <Td>{p.legs?.length ? p.legs.map((l) => `${l.side} ${l.strike} ${l.right}`).join(', ') : p.note}</Td></tr>)}
    </Table>
  )}</Load></div>
}
