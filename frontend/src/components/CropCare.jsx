import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { formatDate } from '../format'
import { PageHeading } from './Workspace'

function requestKey(ref, payload) {
  const signature = JSON.stringify(payload)
  if (ref.current?.signature !== signature) {
    const key = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('')
    ref.current = { key, signature }
  }
  return ref.current.key
}

const helpfulnessLabels = { helped: 'Helped', partly: 'Partly helped', did_not_help: 'Didn’t help' }

function Followup({ onSave, busy }) {
  const [helpfulness, setHelpfulness] = useState('')
  const [note, setNote] = useState('')
  return (
    <form className="form-stack" onSubmit={(event) => {
      event.preventDefault()
      onSave({ helpfulness, note })
    }}>
      <label>Did this step help you decide what to do next?
        <select required value={helpfulness} onChange={(event) => setHelpfulness(event.target.value)}>
          <option value="">Choose an answer</option>
          {Object.entries(helpfulnessLabels).map(([value, label]) => <option value={value} key={value}>{label}</option>)}
        </select>
      </label>
      <label>What happened afterward? (optional)
        <textarea maxLength={1900} value={note} onChange={(event) => setNote(event.target.value)} />
      </label>
      <div><button className="btn btn-primary" type="submit" disabled={busy}>Save follow-up</button></div>
    </form>
  )
}

export default function CropCare({ plan, onDiary, onPhoto, onOpenAdvisor, onDiaryChange }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [selected, setSelected] = useState('')
  const [observationId, setObservationId] = useState('')
  const [photoId, setPhotoId] = useState('')
  const [trend, setTrend] = useState('')
  const [busy, setBusy] = useState(false)
  const pending = useRef(null)
  const writing = useRef(false)

  useEffect(() => {
    let current = true
    api.getCropCare(plan.id).then((result) => {
      if (current) setData(result)
    }).catch((err) => {
      if (current) setError(err.message)
    })
    return () => { current = false }
  }, [plan.id, retry])

  async function save(operation, updateDiary = false) {
    if (writing.current) return
    writing.current = true
    setBusy(true)
    setError('')
    try {
      const next = await operation()
      pending.current = null
      setSelected(next.id)
      setData((saved) => ({ ...saved, decisions: [next, ...saved.decisions.filter((item) => item.id !== next.id)] }))
      if (updateDiary) await onDiaryChange()
    } catch (err) {
      setError(err.message)
    } finally {
      writing.current = false
      setBusy(false)
    }
  }

  const item = data?.decisions.find((entry) => entry.id === selected) ?? data?.decisions[0]
  const observations = plan.events.filter((entry) => entry.kind === 'observation')
  const active = plan.status === 'active'

  return (
    <div className="page-stack">
      <section className="panel form-stack">
        <h2>What should I do next?</h2>
        {!data && !error && <p role="status">Loading your saved notes and photo checks…</p>}
        {error && <div className="notice notice-error" role="alert">
          <p>{error}</p>
          {!data && <button className="text-button" type="button" onClick={() => {
            setError('')
            setRetry((value) => value + 1)
          }}>Try again</button>}
        </div>}
        {data && active && <>
          <p className="muted">Use a saved field note or photo check to decide whether to keep watching or ask a local crop adviser.</p>
          <div className="form-actions">
            <button className="text-button" type="button" onClick={onDiary}>Add a field note</button>
            <button className="text-button" type="button" onClick={onPhoto}>Check a plant photo</button>
            {onOpenAdvisor && <button className="text-button" type="button" onClick={onOpenAdvisor}>Open Field advisor (weather &amp; soil)</button>}
          </div>
          <form className="form-stack" onSubmit={(event) => {
            event.preventDefault()
            const payload = { observation_id: observationId || null, photo_id: photoId || null, symptom_trend: trend }
            save(() => api.requestCropAdvice(plan.id, payload, requestKey(pending, payload)))
          }}>
            <div className="form-grid">
              <label>What did you notice?
                <select value={observationId} onChange={(event) => setObservationId(event.target.value)}>
                  <option value="">Choose a saved note</option>
                  {observations.map((entry) => <option key={entry.event_id} value={entry.event_id}>{formatDate(entry.happened_on)} · {entry.memo.slice(0, 100)}</option>)}
                </select>
              </label>
              <label>Photo check (optional)
                <select value={photoId} onChange={(event) => setPhotoId(event.target.value)}>
                  <option value="">Choose a saved photo check</option>
                  {data.photo_checks.map((photo) => <option key={photo.check_id} value={photo.check_id}>
                    {formatDate(photo.checked_at.slice(0, 10))} · {photo.findings.map((finding) => finding.name).join(', ') ||
                      (photo.status === 'healthy_appearance' ? 'Healthy-looking part' : 'Unclear photo')}
                  </option>)}
                </select>
              </label>
              <label>Are the signs spreading?
                <select required value={trend} onChange={(event) => setTrend(event.target.value)}>
                  <option value="">Choose an answer</option>
                  <option value="steady">They seem to be staying the same</option>
                  <option value="spreading">Yes, they are spreading</option>
                  <option value="unsure">I’m not sure yet</option>
                </select>
              </label>
            </div>
            <div><button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Saving…' : 'Get a next step'}</button></div>
          </form>
        </>}
        {data && !active && !item && <p className="muted">No advice was saved for this season.</p>}
      </section>
      {item && <section className="panel form-stack" aria-live="polite">
        {data.decisions.length > 1 && <label>Saved advice
          <select value={item.id} disabled={busy} onChange={(event) => setSelected(event.target.value)}>
            {data.decisions.map((entry) => <option key={entry.id} value={entry.id}>
              {formatDate(entry.created_at.slice(0, 10))} · {entry.action || 'More information needed'}
            </option>)}
          </select>
        </label>}
        {item.status === 'insufficient_evidence' ? <>
          <h2>More information needed</h2>
          <p>Choose a field note that describes what you saw, or add a clear photo check for this planting.</p>
        </> : <>
          <h2>{item.action}</h2>
          <p>{item.description}</p>
          {item.alternatives.length > 0 && <p className="muted">Another option is to {item.alternatives[0].toLowerCase()}.</p>}
          {item.feedback ? <p className="notice notice-success">Follow-up saved in your diary · {helpfulnessLabels[item.feedback.helpfulness]}.</p>
            : active && !item.work_recorded ? <div><button className="btn btn-secondary" type="button" disabled={busy}
              onClick={() => save(() => api.confirmCropCare(plan.id, item.id), true)}>I did this</button></div>
              : active && <Followup key={item.id} busy={busy}
                onSave={(payload) => save(() => api.recordCropFollowup(plan.id, item.id, payload,
                  requestKey(pending, { id: item.id, ...payload })), true)} />}
        </>}
      </section>}
    </div>
  )
}

export function CropActivity() {
  const [data, setData] = useState(null)
  const [advisorData, setAdvisorData] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let current = true
    Promise.all([
      api.getCropActivity(),
      api.getFieldAdvisorActivity().catch(() => null),
    ]).then(([result, advisor]) => {
      if (current) {
        setData(result)
        setAdvisorData(advisor)
      }
    }).catch((err) => {
      if (current) setError(err.message)
    })
    return () => { current = false }
  }, [retry])

  return (
    <div className="page-stack">
      <PageHeading title="Field activity" description="See the photo checks, advice, and follow-ups saved on your fields." />
      {!data && !error && <p role="status">Loading your field activity…</p>}
      {error && <div role="alert" className="notice notice-error"><p>{error}</p>
        <button className="text-button" type="button" onClick={() => { setError(''); setRetry((value) => value + 1) }}>Try again</button>
      </div>}
      {data && <>
        <section className="panel form-stack">
          <h2>Your crop diary checks</h2>
          <dl className="activity-grid">
            <div><dt>Saved photo checks</dt><dd>{data.photos}</dd></div>
            <div><dt>Quick advice requests</dt><dd>{data.checks}</dd></div>
            <div><dt>Requests needing more information</dt><dd>{data.needs_more_information}</dd></div>
            <div><dt>Completed follow-ups</dt><dd>{data.followups}</dd></div>
          </dl>
        </section>
        {advisorData && <section className="panel form-stack">
          <h2>Field advisor summary</h2>
          <dl className="activity-grid">
            <div><dt>Field advisor requests</dt><dd>{advisorData.advisories_given}</dd></div>
            <div><dt>Work steps recorded</dt><dd>{advisorData.steps_recorded}</dd></div>
            <div><dt>Completed follow-ups</dt><dd>{advisorData.followups_completed}</dd></div>
            <div><dt>Low-priority checks skipped</dt><dd>{advisorData.checks_skipped}</dd></div>
            <div><dt>Check priority updates</dt><dd>{advisorData.priority_updates}</dd></div>
          </dl>
          {advisorData.followups_completed > 0 && advisorData.prediction_error != null && (
            <details className="evidence-details">
              <summary>How close were the Field advisor estimates?</summary>
              <p>Average difference from what you reported, scored from 0 to 100 for how helpful each step was.</p>
              <p>Estimate using your past field history: <strong>{advisorData.prediction_error.toFixed(1)} points</strong></p>
              {advisorData.starting_error != null && (
                <p>Baseline estimate without local weather/soil weighting: <strong>{advisorData.starting_error.toFixed(1)} points</strong></p>
              )}
            </details>
          )}
        </section>}
        {data.followups > 0 && <details className="panel evidence-details">
          <summary>How close were the quick diary estimates?</summary>
          <p>Average difference from what you reported, scored from 0 to 100 for how helpful each step was.</p>
          <p>Estimate using earlier feedback <strong>{data.prediction_error.toFixed(1)} points</strong></p>
          <p>Starting estimate <strong>{data.fixed_prior_error.toFixed(1)} points</strong></p>
          <p>Both figures use the same completed follow-ups. They measure how helpful you found the steps.</p>
        </details>}
      </>}
    </div>
  )
}
