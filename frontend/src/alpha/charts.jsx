import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { bps, day, num } from './ui'

// Checked for colour-blind separation and contrast on the slate-800 card.
export const BLUE = '#338ced'
export const ORANGE = '#e76624'
const axis = { stroke: '#64748b', tick: { fill: '#94a3b8', fontSize: 12 }, tickLine: false, axisLine: false }
const grid = <CartesianGrid stroke="#334155" vertical={false} />
const tip = {
  contentStyle: { background: '#0f172a', border: '1px solid #475569', borderRadius: 8, color: '#e2e8f0', fontSize: 13 },
  itemStyle: { color: '#e2e8f0' }, labelStyle: { color: '#94a3b8' },
}

export const Key = ({ items }) => (
  <div className="mb-2 flex flex-wrap gap-4 text-sm text-slate-300">
    {items.map(([c, l]) => <span key={l} className="flex items-center gap-2"><span className="h-0.5 w-4" style={{ background: c }} />{l}</span>)}
  </div>
)

export function Equity({ points }) {
  // Both lines share the hand-over point so the curve is continuous.
  const cut = points.findIndex((p) => p.period === 'holdout')
  const data = points.map((p, i) => ({
    date: p.date,
    validation: p.period === 'validation' ? p.net : null,
    holdout: p.period === 'holdout' || i === cut - 1 ? p.net : null,
  }))
  return (
    <figure>
      {cut >= 0 && <Key items={[[BLUE, 'Walk-forward validation'], [ORANGE, 'Final holdout']]} />}
      <div className="h-64">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ left: 0, right: 12, top: 8 }}>
            {grid}
            <XAxis dataKey="date" {...axis} minTickGap={60} tickFormatter={(d) => new Date(d).toLocaleDateString('en-IN', { month: 'short', year: '2-digit' })} />
            <YAxis {...axis} width={56} />
            <ReferenceLine y={0} stroke="#64748b" />
            <Tooltip {...tip} labelFormatter={day} formatter={(v, n) => [bps(v, 0), n === 'holdout' ? 'Holdout' : 'Validation']} />
            <Line dataKey="validation" stroke={BLUE} strokeWidth={2} dot={false} isAnimationActive={false} />
            <Line dataKey="holdout" stroke={ORANGE} strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="text-sm text-slate-400">Running total after costs, in basis points of futures notional.</figcaption>
    </figure>
  )
}

export const NetBars = ({ data, x, y = 'net', label }) => (
  <div className="h-48">
    <ResponsiveContainer>
      <BarChart data={data} margin={{ left: 0, right: 8, top: 8 }}>
        {grid}
        <XAxis dataKey={x} {...axis} interval={0} />
        <YAxis {...axis} width={48} />
        <ReferenceLine y={0} stroke="#94a3b8" />
        <Tooltip {...tip} cursor={{ fill: '#33415566' }} formatter={(v) => [bps(v), label]} />
        <Bar dataKey={y} fill={BLUE} maxBarSize={28} radius={3} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  </div>
)

export const Lags = ({ data, band }) => (
  <div className="h-44">
    <ResponsiveContainer>
      <BarChart data={data} margin={{ left: 0, right: 8, top: 8 }}>
        {grid}
        <XAxis dataKey="lag" {...axis} tickFormatter={(k) => `${k * 5}m`} />
        <YAxis {...axis} width={48} />
        <ReferenceLine y={0} stroke="#94a3b8" />
        {[band, -band].map((b) => <ReferenceLine key={b} y={b} stroke="#94a3b8" strokeDasharray="4 4" />)}
        <Tooltip {...tip} cursor={{ fill: '#33415566' }} labelFormatter={(k) => `${k * 5} minutes`} formatter={(v) => [num(v, 3), 'Correlation']} />
        <Bar dataKey="value" maxBarSize={24} radius={3} isAnimationActive={false}>
          {data.map((d) => <Cell key={d.lag} fill={Math.abs(d.value) > band ? BLUE : '#64748b'} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  </div>
)

export const Cusum = ({ path, warn, alarm }) => (
  <div className="h-44">
    <ResponsiveContainer>
      <LineChart data={path.map((v, i) => ({ trade: i + 1, v }))} margin={{ left: 0, right: 12, top: 16 }}>
        {grid}
        <XAxis dataKey="trade" {...axis} minTickGap={40} />
        <YAxis {...axis} width={40} domain={[0, (m) => Math.ceil(Math.max(m, alarm + 1))]} />
        <ReferenceLine y={warn} stroke="#94a3b8" strokeDasharray="4 4" label={{ value: 'Watch', fill: '#cbd5e1', fontSize: 12, position: 'insideBottomLeft' }} />
        <ReferenceLine y={alarm} stroke="#eb6263" strokeDasharray="4 4" label={{ value: 'Suspend', fill: '#cbd5e1', fontSize: 12, position: 'insideBottomLeft' }} />
        <Tooltip {...tip} labelFormatter={(t) => `After trade ${t}`} formatter={(v) => [num(v), 'Evidence of decay']} />
        <Line dataKey="v" stroke={BLUE} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  </div>
)
