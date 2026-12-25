import { useEffect, useRef, useState } from 'react'
import { ArrowRight, Check, CloudSun, Compass, History, Sprout } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { PageHeading } from './Workspace'

const stageOptions = [
  { value: '', label: 'Use stage from my crop diary' },
  { value: 'vegetative', label: 'Young plants / leafy growth' },
  { value: 'flowering', label: 'Flowering' },
  { value: 'fruiting', label: 'Fruiting / pod filling' },
]

const conditionOptions = [
  { value: '', label: 'Use latest plant photo check (if available)' },
  { value: 'none', label: 'Looks healthy' },
  { value: 'low', label: 'A few mild spots or signs' },
  { value: 'moderate', label: 'Noticeable spots or stress' },
  { value: 'high', label: 'Spreading fast / severe' },
]

const helpfulnessLabels = {
  helped: 'Yes, this step helped',
  partly: 'It partly helped',
  did_not_help: 'It did not help',
}

function makeKey(ref, payload) {
  const sig = JSON.stringify(payload)
  if (ref.current?.sig !== sig) {
    const key = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, '0')).join('')
    ref.current = { key, sig }
  }
  return ref.current.key
}

function formatWindowSpan(startIso, endIso) {
  if (!startIso || !endIso) return ''
  const fmt = { hour: 'numeric', minute: '2-digit' }
  return `${new Date(startIso).toLocaleTimeString('en-IN', fmt)} – ${new Date(endIso).toLocaleTimeString('en-IN', fmt)}`
}

function formatSoilSummary(soil) {
  if (!soil) return ''
  const parts = []
  if (soil.ph != null) parts.push(`pH ${soil.ph}`)
  if (soil.nitrogen != null) parts.push(`N ${soil.nitrogen}`)
  if (soil.phosphorus != null) parts.push(`P ${soil.phosphorus}`)
  if (soil.potassium != null) parts.push(`K ${soil.potassium}`)
  return parts.join(' · ') || 'Saved soil record'
}

function AgroSLMAssistant({ cultivationId }) {
  const [question, setQuestion] = useState('')
  const [language, setLanguage] = useState('en')
  const [asking, setAsking] = useState(false)
  const [reply, setReply] = useState(null)
  const [err, setErr] = useState('')

  async function onAsk(event) {
    event.preventDefault()
    if (!question.trim() || asking) return
    setAsking(true)
    setErr('')
    try {
      setReply(await api.askAssistant({
        question: question.trim(),
        language,
        cultivation_id: cultivationId || null,
      }))
    } catch (e) {
      setErr(e.message)
    } finally {
      setAsking(false)
    }
  }

  return (
    <section className="panel form-stack" aria-label="Agro-SLM contextual assistant">
      <div className="panel-title">
        <span className="panel-icon"><Sprout size={19} aria-hidden="true" /></span>
        <h2>Ask Agro-SLM assistant</h2>
      </div>
      <p className="muted">Get cited, evidence-grounded answers on irrigation, fertilizers, crop health, risks, and costs. Never fabricates dosages or auto-creates tasks.</p>
      <form className="form-stack" onSubmit={onAsk}>
        <div className="form-grid">
          <label>Your question
            <input
              type="text"
              minLength={2}
              maxLength={1000}
              required
              placeholder="e.g. What is the irrigation advice and fertilizer price?"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={asking}
            />
          </label>
          <label>Language
            <select value={language} onChange={(e) => setLanguage(e.target.value)} disabled={asking}>
              <option value="en">English</option>
              <option value="te">తెలుగు (Telugu)</option>
              <option value="hi">हिन्दी (Hindi)</option>
              <option value="ta">தமிழ் (Tamil)</option>
            </select>
          </label>
        </div>
        <div className="form-actions">
          <button className="btn btn-secondary" type="submit" disabled={asking}>
            {asking ? 'Consulting agents…' : 'Ask assistant'} <ArrowRight size={16} />
          </button>
        </div>
      </form>
      {err && <p className="notice notice-error" role="alert">{err}</p>}
      {reply && (
        <div className="notice" role="status">
          <p style={{ whiteSpace: 'pre-wrap' }}>{reply.slm_response?.answer}</p>
          <small className="field-help">
            Agents: {(reply.agents_consulted || []).join(' → ')} · Backend: {reply.slm_response?.backend_used}
          </small>
        </div>
      )}
    </section>
  )
}

export default function FieldAdvisor({ field, initialDraft, onClearDraft, onAddField, onCheckPhoto, onOpenCrop, onOpenActivity }) {
  const [focus, setFocus] = useState(initialDraft?.focus || 'crop_protection')
  const [overview, setOverview] = useState(null)
  const [weather, setWeather] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [selectedId, setSelectedId] = useState('')

  const [stage, setStage] = useState('')
  const [condition, setCondition] = useState(initialDraft?.condition ?? '')
  const [useWeather, setUseWeather] = useState(true)
  const [useSoil, setUseSoil] = useState(true)
  const [shareDistrict, setShareDistrict] = useState(true)
  const [notes, setNotes] = useState(initialDraft?.notes ?? '')

  const [helpfulness, setHelpfulness] = useState('')
  const [feedbackNote, setFeedbackNote] = useState('')
  const [notice, setNotice] = useState('')
  const keyRef = useRef(null)
  const fbKeyRef = useRef(null)

  const fieldId = field?.field_id
  const latitude = field?.latitude ?? field?.farm?.latitude
  const longitude = field?.longitude ?? field?.farm?.longitude
  const hasCoordinates = Number.isFinite(latitude) && Number.isFinite(longitude)

  useEffect(() => {
    if (!initialDraft) return
    if (initialDraft.focus) setFocus(initialDraft.focus)
    if (initialDraft.condition != null) setCondition(initialDraft.condition)
    if (initialDraft.notes != null) setNotes(initialDraft.notes)
  }, [initialDraft])

  useEffect(() => {
    if (!hasCoordinates) {
      setWeather(null)
      return
    }
    let active = true
    api.getWeather(latitude, longitude).then((res) => {
      if (active) setWeather(res)
    }).catch(() => {
      if (active) setWeather(null)
    })
    return () => { active = false }
  }, [hasCoordinates, latitude, longitude])

  useEffect(() => {
    if (!fieldId) {
      setLoading(false)
      return
    }
    let active = true
    setLoading(true)
    setError('')
    api.getFieldAdvisorOverview(fieldId, focus).then((data) => {
      if (!active) return
      setOverview(data)
      setSelectedId((prev) => (data.advisories.some((a) => a.id === prev) ? prev : (data.advisories[0]?.id ?? '')))
    }).catch((err) => {
      if (active) setError(err.message)
    }).finally(() => {
      if (active) setLoading(false)
    })
    return () => { active = false }
  }, [fieldId, focus])

  async function refresh() {
    if (!fieldId) return
    const data = await api.getFieldAdvisorOverview(fieldId, focus)
    setOverview(data)
  }

  async function handleAdvise(event) {
    event.preventDefault()
    if (!fieldId || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    const payload = {
      field_id: fieldId,
      focus,
      crop: overview?.active_crop?.crop_name || initialDraft?.crop || null,
      stage: stage || null,
      condition: condition || null,
      use_weather: useWeather,
      use_soil: useSoil,
      share_district_learning: shareDistrict,
      notes,
    }
    try {
      const created = await api.requestFieldAdvice(payload, makeKey(keyRef, payload))
      keyRef.current = null
      setSelectedId(created.id)
      setOverview((prev) => prev ? { ...prev, advisories: [created, ...prev.advisories.filter((a) => a.id !== created.id)] } : prev)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleWork(adviceId, status = 'performed', actualStepId = null) {
    if (busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      await api.recordFieldWork(adviceId, { status, actual_step_id: actualStepId })
      await refresh()
      setNotice(status === 'performed' ? 'Saved your field work. Come back later to share how it worked.' : 'Saved that you chose not to do this step.')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleFeedback(event, adviceId) {
    event.preventDefault()
    if (busy || !helpfulness) return
    setBusy(true)
    setError('')
    setNotice('')
    const payload = { helpfulness, note: feedbackNote }
    try {
      const result = await api.submitFieldFeedback(adviceId, payload, makeKey(fbKeyRef, { adviceId, ...payload }))
      fbKeyRef.current = null
      setHelpfulness('')
      setFeedbackNote('')
      setNotice(result.learning_summary)
      await refresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleRestore(version) {
    if (busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const res = await api.restoreFieldPriorities({
        focus,
        target_version: version,
        reason: 'Restored earlier local check priorities',
      })
      setNotice(`Restored local check priorities from snapshot #${res.restored_from}.`)
      await refresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  if (!field) {
    return (
      <div className="page-stack">
        <PageHeading title="Field advisor" description="Get practical next steps using your field checks, local weather, and past results." />
        <section className="panel form-stack">
          <h2>Add your field first</h2>
          <p className="muted">Tell us where your field is located so AgroNexus can check local weather and soil conditions for you.</p>
          <div><button className="btn btn-primary" type="button" onClick={onAddField}>Add a field <ArrowRight size={17} /></button></div>
        </section>
      </div>
    )
  }

  const currentAdvice = overview?.advisories.find((a) => a.id === selectedId) ?? overview?.advisories[0] ?? null

  return (
    <div className="page-stack">
      <PageHeading
        title="Field advisor"
        description={`${field.name}${overview?.field?.location ? ' · ' + overview.field.location : ''} — Clear next steps that learn from your field results.`}
      />

      {error && <div className="notice notice-error" role="alert"><p>{error}</p></div>}
      {notice && <p className="notice notice-success" role="status"><Check size={17} /> {notice}</p>}

      {loading && <p className="panel loading" role="status">Checking your field details…</p>}

      {overview && !loading && <>
        <AgroSLMAssistant cultivationId={overview?.active_crop?.id || null} />
        <section className="panel form-stack">
          <div className="panel-title">
            <span className="panel-icon"><Compass size={19} aria-hidden="true" /></span>
            <h2>Ask for a next step</h2>
            {(overview.active_crop || initialDraft?.crop) && (
              <span className="status-tag"><Sprout size={14} /> {overview.active_crop?.crop_name || initialDraft.crop}</span>
            )}
          </div>

          {initialDraft?.summary && (
            <div className="notice" role="status">
              <p><strong>Pre-filled from your plant photo check:</strong> {initialDraft.summary}</p>
              {onClearDraft && (
                <button className="text-button" type="button" onClick={onClearDraft}>Dismiss note</button>
              )}
            </div>
          )}

          {weather?.field_work_window && weather.field_work_window.status !== 'unavailable' && (
            <div className={`notice ${weather.field_work_window.status === 'good' ? 'notice-success' : 'notice-caution'}`} role="status">
              <p>
                <strong>Today’s spray &amp; field-work window:</strong> {weather.field_work_window.headline}
                {weather.field_work_window.best_start && weather.field_work_window.best_end && (
                  <> ({formatWindowSpan(weather.field_work_window.best_start, weather.field_work_window.best_end)})</>
                )}
              </p>
              <p className="muted">{weather.field_work_window.summary}</p>
            </div>
          )}

          <form className="form-stack" onSubmit={handleAdvise}>
            <div className="form-grid">
              <label>What do you need help with?
                <select value={focus} onChange={(e) => setFocus(e.target.value)} disabled={busy}>
                  {overview.focus_options.map((opt) => (
                    <option key={opt.id} value={opt.id}>{opt.label}</option>
                  ))}
                </select>
              </label>
              <label>Crop growth stage
                <select value={stage} onChange={(e) => setStage(e.target.value)} disabled={busy}>
                  {stageOptions.map((opt) => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                  ))}
                </select>
                {overview.active_crop?.stage && !stage && (
                  <small className="muted">Currently saved in diary: {overview.active_crop.stage}</small>
                )}
              </label>
              <label>What do you see on the crop?
                <select value={condition} onChange={(e) => setCondition(e.target.value)} disabled={busy}>
                  {conditionOptions.map((opt) => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                  ))}
                </select>
                {overview.latest_photo && !condition && (
                  <small className="muted">Latest photo check: {overview.latest_photo.status.replaceAll('_', ' ')}</small>
                )}
              </label>
            </div>

            <div className="form-grid">
              <label className="checkbox-row">
                <input type="checkbox" checked={useWeather} onChange={(e) => setUseWeather(e.target.checked)} disabled={busy} />
                <span>Include local rain and humidity forecast</span>
              </label>
              <label className="checkbox-row">
                <input type="checkbox" checked={useSoil} onChange={(e) => setUseSoil(e.target.checked)} disabled={busy} />
                <span>
                  Include soil moisture and fertility checks
                  {overview.latest_soil_test
                    ? <small className="muted"> · Latest farm soil test: {formatSoilSummary(overview.latest_soil_test)}</small>
                    : <small className="muted"> · No saved soil test yet</small>}
                </span>
              </label>
              <label className="checkbox-row">
                <input type="checkbox" checked={shareDistrict} onChange={(e) => setShareDistrict(e.target.checked)} disabled={busy} />
                <span>Compare with anonymized field results in my district</span>
              </label>
            </div>

            <label>Extra note (optional)
              <input
                type="text"
                maxLength={300}
                placeholder="For example: spotted yellowing on lower leaves after yesterday's shower"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                disabled={busy}
              />
            </label>

            <div className="form-actions">
              <button className="btn btn-primary" type="submit" disabled={busy}>
                {busy ? 'Checking your field…' : 'Get next step'}
              </button>
              {onCheckPhoto && (
                <button className="btn btn-secondary" type="button" onClick={onCheckPhoto} disabled={busy}>
                  Check a plant photo
                </button>
              )}
              {onOpenCrop && overview.active_crop && (
                <button className="text-button" type="button" onClick={onOpenCrop} disabled={busy}>
                  Open my crop diary
                </button>
              )}
              {onOpenActivity && (
                <button className="text-button" type="button" onClick={onOpenActivity} disabled={busy}>
                  See field activity
                </button>
              )}
            </div>
          </form>
        </section>

        {currentAdvice && (
          <section className="panel form-stack" aria-live="polite">
            <div className="panel-title">
              <span className="panel-icon"><CloudSun size={19} aria-hidden="true" /></span>
              <h2>{currentAdvice.status === 'ready' ? currentAdvice.recommended_step.title : 'More details needed first'}</h2>
              <span className="status-tag">{currentAdvice.focus_label}</span>
            </div>

            {overview.advisories.length > 1 && (
              <label>Saved advice history
                <select value={currentAdvice.id} onChange={(e) => setSelectedId(e.target.value)} disabled={busy}>
                  {overview.advisories.map((entry) => (
                    <option key={entry.id} value={entry.id}>
                      {formatDate(entry.created_at.slice(0, 10))} · {entry.recommended_step?.title || 'More details needed'}
                    </option>
                  ))}
                </select>
              </label>
            )}

            {currentAdvice.status === 'ready' ? (
              <>
                <p>{currentAdvice.recommended_step.summary}</p>
                <div className="notice">
                  <p>
                    <strong>{currentAdvice.recommended_step.expected_outlook}</strong> · {currentAdvice.recommended_step.why_this_step}
                    {' '}{currentAdvice.similar_cases_summary}
                  </p>
                </div>

                {currentAdvice.recommended_step.cautions?.length > 0 && (
                  <div className="notice notice-caution">
                    <p>{currentAdvice.recommended_step.cautions.join(' ')}</p>
                  </div>
                )}

                {currentAdvice.safer_alternatives?.length > 0 && (
                  <details className="evidence-details">
                    <summary>Other options you could consider</summary>
                    <ul>
                      {currentAdvice.safer_alternatives.map((alt) => (
                        <li key={alt.id}><strong>{alt.title}</strong> — {alt.summary}</li>
                      ))}
                    </ul>
                  </details>
                )}

                {currentAdvice.local_guidance?.length > 0 && (
                  <details className="evidence-details">
                    <summary>Local crop guide notes</summary>
                    {currentAdvice.local_guidance.map((g, idx) => (
                      <p key={idx}><strong>{g.title}</strong> ({g.source}): {g.guidance}</p>
                    ))}
                  </details>
                )}

                <div className="form-stack">
                  <h3>Follow-up on what happened</h3>
                  {!currentAdvice.work_recorded ? (
                    <div className="form-actions">
                      <button
                        className="btn btn-primary"
                        type="button"
                        disabled={busy}
                        onClick={() => handleWork(currentAdvice.id, 'performed')}
                      >
                        I did this step
                      </button>
                      <button
                        className="btn btn-secondary"
                        type="button"
                        disabled={busy}
                        onClick={() => handleWork(currentAdvice.id, 'not_performed')}
                      >
                        I did something else / waited
                      </button>
                    </div>
                  ) : currentAdvice.feedback ? (
                    <p className="notice notice-success">
                      <strong>{helpfulnessLabels[currentAdvice.feedback.helpfulness] || 'Follow-up saved'}:</strong>{' '}
                      {currentAdvice.feedback.summary}
                    </p>
                  ) : currentAdvice.work_recorded.status !== 'performed' ? (
                    <p className="muted">You recorded that this step was skipped, so it will not bias future crop estimates.</p>
                  ) : (
                    <form className="form-stack" onSubmit={(e) => handleFeedback(e, currentAdvice.id)}>
                      <label>How did the crop respond after this step?
                        <select required value={helpfulness} onChange={(e) => setHelpfulness(e.target.value)} disabled={busy}>
                          <option value="">Choose an answer</option>
                          {Object.entries(helpfulnessLabels).map(([val, label]) => (
                            <option key={val} value={val}>{label}</option>
                          ))}
                        </select>
                      </label>
                      <label>What changed in the field? (optional)
                        <textarea
                          rows={2}
                          maxLength={1900}
                          placeholder="For example: leaf spots stopped spreading after 4 days"
                          value={feedbackNote}
                          onChange={(e) => setFeedbackNote(e.target.value)}
                          disabled={busy}
                        />
                      </label>
                      <div>
                        <button className="btn btn-primary" type="submit" disabled={busy}>
                          {busy ? 'Saving…' : 'Save outcome & update learning'}
                        </button>
                      </div>
                    </form>
                  )}
                </div>
              </>
            ) : (
              <div className="notice notice-caution">
                <p>{currentAdvice.status_message}</p>
              </div>
            )}

            <details className="evidence-details">
              <summary>Which checks were used for this advice</summary>
              <ul className="plant-findings">
                {currentAdvice.checks_used.map((chk, idx) => (
                  <li key={idx}>
                    <strong>{chk.name}:</strong> {chk.status} — {chk.detail}
                  </li>
                ))}
              </ul>
            </details>
          </section>
        )}

        <section className="panel form-stack">
          <div className="panel-title">
            <span className="panel-icon"><History size={19} aria-hidden="true" /></span>
            <h2>What AgroNexus checks first</h2>
            <span className="status-tag">Snapshot #{overview.priority_version}</span>
          </div>
          <p className="muted">
            AgroNexus always verifies your crop stage and plant condition first. For optional local checks, it focuses on the ones that proved most useful in past seasons and pauses low-impact ones to save extra lookups.
          </p>
          <div className="form-grid">
            {overview.check_priorities.map((item) => (
              <div key={item.key} className="panel">
                <div className="field-summary-row">
                  <strong>{item.label}</strong>
                  <span className="status-tag">{item.priority_percent}% · {item.status}</span>
                </div>
                <small className="muted">{item.reason}</small>
              </div>
            ))}
          </div>
          {overview.priority_history.length > 1 && (
            <details className="evidence-details">
              <summary>Previous priority snapshots</summary>
              <ul>
                {overview.priority_history.map((snap) => (
                  <li key={snap.version} className="field-summary-row">
                    <span>
                      <strong>Snapshot #{snap.version}</strong> {snap.active ? '(Current)' : ''} — {snap.note}
                    </span>
                    {!snap.active && (
                      <button
                        className="btn btn-secondary btn-compact"
                        type="button"
                        disabled={busy}
                        onClick={() => handleRestore(snap.version)}
                      >
                        Restore
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </section>
      </>}
    </div>
  )
}
