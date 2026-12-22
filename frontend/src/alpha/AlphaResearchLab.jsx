import { useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import { useData } from './api'
import Evidence from './Evidence'
import { Failures } from './Failures'
import Registered from './Registered'
import { Candidates, Decay, Jobs, Paper, Patterns, Ranking, Validation } from './screens'
import { Load } from './ui'

const TABS = [['jobs', 'Discovery jobs'], ['registered', 'Registered hypotheses'], ['patterns', 'Market patterns'], ['candidates', 'Alpha candidates'], ['validation', 'Validation'], ['failures', 'Failure analysis'],
  ['ranking', 'Strategy ranking'], ['decay', 'Decay monitor'], ['paper', 'Paper trading']]

/** Self-contained: render <AlphaResearchLab /> anywhere, including as a tab of the options dashboard. */
export default function AlphaResearchLab() {
  const status = useData('/status', 30000)
  const [tab, setTab] = useState('jobs')
  const [job, setJob] = useState(null)
  const [report, setReport] = useState(null)
  return (
    <Load q={status}>{(s) => (
      <>
        {s.synthetic && (
          <div className="mb-5 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-100">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            Simulated data. These results test the software and say nothing about real markets.
          </div>
        )}
        <nav aria-label="Alpha Research Lab" className="mb-6 flex overflow-x-auto border-b border-slate-700">
          {TABS.map(([k, label]) => (
            <button key={k} onClick={() => setTab(k)} aria-current={tab === k ? 'page' : undefined}
              className={`whitespace-nowrap border-b-2 px-4 py-3 text-sm font-medium focus:outline-none focus-visible:bg-slate-800 ${
                tab === k ? 'border-emerald-400 text-emerald-400' : 'border-transparent text-slate-400 hover:text-white'}`}>{label}</button>
          ))}
        </nav>
        {tab === 'jobs' && <Jobs status={s} onJob={(id) => { setJob(id); setTab('candidates'); status.reload() }} />}
        {tab === 'registered' && <Registered />}
        {tab === 'patterns' && <Patterns job={job} />}
        {tab === 'candidates' && <Candidates job={job} onOpen={setReport} />}
        {tab === 'validation' && <Validation job={job} status={s} onOpen={setReport} />}
        {tab === 'failures' && <Failures job={job} onOpen={setReport} />}
        {tab === 'ranking' && <Ranking onOpen={setReport} />}
        {tab === 'decay' && <Decay />}
        {tab === 'paper' && <Paper />}
        {report && <Evidence id={report} onClose={() => setReport(null)} />}
      </>
    )}</Load>
  )
}
