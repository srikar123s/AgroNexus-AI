import { useState } from 'react'
import { api } from '../api'
import { PageHeading } from './Workspace'

const policyNames = {
  fixed: 'Fixed',
  outcome_only: 'Outcome learning only',
  evidence_only: 'Evidence learning only (ERP)',
  joint: 'Both learning methods',
}

export default function ResearchLab() {
  const [cycles, setCycles] = useState('30')
  const [seed, setSeed] = useState('42')
  const [result, setResult] = useState(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')

  async function run(event) {
    event.preventDefault()
    setRunning(true)
    setResult(null)
    setError('')
    try {
      setResult(await api.runResearchBenchmark({ cycles: Number(cycles), seed: Number(seed) }))
    } catch (err) {
      setError(err.message)
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="page-stack">
      <PageHeading title="Research lab" description="Compare four decision policies on the same simulated tomato cases. The run uses its own data and models a 0–100 outcome score." />
      <form className="panel form-stack" onSubmit={run}>
        <div className="form-grid">
          <label>Number of cases
            <input type="number" min="10" max="100" step="1" required value={cycles}
              disabled={running} onChange={(event) => setCycles(event.target.value)} />
          </label>
          <label>Seed
            <input type="number" min="0" max="2147483647" step="1" required value={seed}
              disabled={running} onChange={(event) => setSeed(event.target.value)}
              aria-describedby="research-seed-hint" />
            <small id="research-seed-hint" className="muted">Reuse the seed and case count to repeat a run.</small>
          </label>
        </div>
        <div><button className="btn btn-primary" type="submit" disabled={running}>Run benchmark</button></div>
        {running && <p role="status">Running the four policies…</p>}
        {error && <p className="notice notice-error" role="alert">{error}</p>}
      </form>
      {result && <section className="panel form-stack research-report" aria-labelledby="benchmark-heading">
        <h2 id="benchmark-heading">Benchmark results</h2>
        <p role="status" className="muted">{result.cycles} cases per policy · Seed {result.seed}</p>
        <div className="research-results" tabIndex={0} role="region" aria-label="Benchmark comparison">
          <table aria-labelledby="benchmark-heading">
            <thead><tr>
              <th scope="col">Policy</th>
              <th scope="col">Prediction error</th>
              <th scope="col">Mean outcome</th>
              <th scope="col">Best actions</th>
              <th scope="col">Mean evidence cost</th>
              <th scope="col">No action advised</th>
              <th scope="col">Outcome updates</th>
              <th scope="col">ERP updates</th>
            </tr></thead>
            <tbody>
              {Object.entries(policyNames).map(([id, name]) => {
                const row = result.results[id]
                return <tr key={id}>
                  <th scope="row">{name}</th>
                  <td>{row.outcome_mae?.toFixed(2) ?? 'Unavailable'}</td>
                  <td>{row.mean_outcome.toFixed(2)}</td>
                  <td>{row.best_choices} / {row.recommendations}</td>
                  <td>{row.mean_evidence_cost.toFixed(2)}</td>
                  <td>{row.abstentions}</td>
                  <td>{row.outcome_updates}</td>
                  <td>{row.evidence_updates}</td>
                </tr>
              })}
            </tbody>
          </table>
        </div>
        <details className="evidence-details">
          <summary>How to read the results</summary>
          <p>Prediction error is the average difference between predicted and simulated outcomes for the actions each policy recommended. Best actions counts how often the selected action achieved the highest simulated score among feasible actions.</p>
          <p>Mean outcome includes the simulated referral score when the policy asks for more evidence. Evidence cost uses simulated source costs per case.</p>
        </details>
      </section>}
    </div>
  )
}
