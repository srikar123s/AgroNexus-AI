import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import './CultivationPlan.css'

const eventLabels = {
  stage: 'Growth stage',
  task: 'Task completed',
  observation: 'Field observation',
  intervention: 'Intervention performed',
  outcome: 'Outcome observed',
  harvest: 'Harvest',
  finish: 'Cultivation finished',
}

function newRequestKey() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('')
}

function todayIn(timezone) {
  try {
    const parts = Object.fromEntries(
      new Intl.DateTimeFormat('en', { timeZone: timezone, year: 'numeric', month: '2-digit', day: '2-digit' })
        .formatToParts().map(({ type, value }) => [type, value]),
    )
    return [parts.year, parts.month, parts.day].join('-')
  } catch {
    return undefined
  }
}

function DiaryEntry({ plan, onSave, busy }) {
  const [kind, setKind] = useState('observation')
  const [date, setDate] = useState(() => todayIn(plan.timezone))
  const [memo, setMemo] = useState('')
  const [target, setTarget] = useState('')
  const stages = plan.guidance?.stages ?? []
  const interventions = plan.events.filter((entry) => entry.kind === 'intervention')

  async function submit(event) {
    event.preventDefault()
    const entry = { kind, happened_on: date, memo }
    if (kind === 'stage') entry.stage = target
    if (kind === 'outcome') entry.related_event_id = target
    if (await onSave(entry)) {
      setMemo('')
      setTarget('')
    }
  }

  return (
    <form className="auth-form" onSubmit={submit}>
      <label>Entry type
        <select value={kind} onChange={(e) => { setKind(e.target.value); setTarget('') }}>
          {Object.entries(eventLabels)
            .filter(([value]) => value !== 'task' && (value !== 'stage' || stages.length) && (value !== 'outcome' || interventions.length))
            .map(([value, text]) => <option key={value} value={value}>{text}</option>)}
        </select>
      </label>
      <label>Date<input type="date" required min={plan.start_date} max={todayIn(plan.timezone)} value={date} onChange={(e) => setDate(e.target.value)} /></label>
      {kind === 'stage' && (
        <label>Observed stage
          <select required value={target} onChange={(e) => setTarget(e.target.value)}>
            <option value="">Select a stage</option>
            {stages.map((stage) => <option key={stage.id} value={stage.id}>{stage.label}</option>)}
          </select>
        </label>
      )}
      {kind === 'outcome' && (
        <label>Intervention
          <select required value={target} onChange={(e) => setTarget(e.target.value)}>
            <option value="">Select the action performed</option>
            {interventions.map((item) => <option key={item.event_id} value={item.event_id}>{item.happened_on} · {item.memo}</option>)}
          </select>
        </label>
      )}
      <label>What happened?
        <textarea required={kind !== 'stage'} maxLength={2000} value={memo} onChange={(e) => setMemo(e.target.value)} />
      </label>
      {kind === 'finish' && <p>Finishing archives this planting and makes the field available for a new one.</p>}
      <button className="primary-cta" type="submit" disabled={busy}>{kind === 'finish' ? 'Finish cultivation' : 'Save diary entry'}</button>
    </form>
  )
}

export default function CultivationPlan({ selectedCrop, preferredFieldId, onFarmSetup, onCropSelection }) {
  const [fields, setFields] = useState(null)
  const [fieldId, setFieldId] = useState('')
  const [history, setHistory] = useState([])
  const [plan, setPlan] = useState(null)
  const [cropName, setCropName] = useState(selectedCrop)
  const [plantingDate, setPlantingDate] = useState('')
  const [plantingBasis, setPlantingBasis] = useState('transplanting')
  const [timezone, setTimezone] = useState(() => Intl.DateTimeFormat().resolvedOptions().timeZone || 'Asia/Kolkata')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [fieldReady, setFieldReady] = useState(false)
  const [retry, setRetry] = useState(0)
  const [fieldsRetry, setFieldsRetry] = useState(0)
  const [busy, setBusy] = useState(false)
  const saving = useRef(false)
  const pending = useRef(null)

  useEffect(() => {
    let current = true
    api.listOwnedFarms().then((farms) => {
      if (!current) return
      const owned = farms.flatMap((farm) => farm.fields.map((field) => ({
        ...field, label: `${farm.name} / ${field.name}`,
      })))
      const preferred = sessionStorage.getItem('agronexus-plan-field') || preferredFieldId
      const choice = owned.find((field) => field.field_id === preferred) ?? owned.find((field) => field.active) ?? owned[0]
      setFields(owned)
      setLoading(!!choice)
      setFieldId(choice?.field_id ?? '')
    }).catch((err) => {
      if (current) setError(err.message)
    })
    return () => { current = false }
  }, [preferredFieldId, fieldsRetry])

  useEffect(() => {
    let current = true
    if (!fieldId) return undefined
    sessionStorage.setItem('agronexus-plan-field', fieldId)
    Promise.all([api.getActiveCultivation(fieldId), api.listCultivations(fieldId)])
      .then(async ([active, entries]) => {
        if (!current) return
        const viewed = sessionStorage.getItem('agronexus-plan-history')
        const archived = entries.find((entry) => entry.status === 'finished' && entry.id === viewed)
        const restored = archived ? await api.getCultivationPlan(archived.id) : active.cultivation
        if (!current) return
        setPlan(restored)
        setHistory(entries)
        setFieldReady(true)
      }).catch((err) => { if (current) setError(err.message) })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [fieldId, retry])

  async function mutate(operation, identity, refreshHistory = false) {
    if (saving.current) return false
    saving.current = true
    setBusy(true)
    setError('')
    const signature = JSON.stringify(identity)
    if (pending.current?.signature !== signature) pending.current = { signature, key: newRequestKey() }
    try {
      const updated = await operation(pending.current.key)
      setPlan(updated)
      pending.current = null
      if (updated.status === 'finished') sessionStorage.setItem('agronexus-plan-history', updated.id)
      else sessionStorage.removeItem('agronexus-plan-history')
      if (refreshHistory) {
        setHistory(await api.listCultivations(fieldId))
      }
      return true
    } catch (err) {
      setError(err.message)
      return false
    } finally {
      setBusy(false)
      saving.current = false
    }
  }

  function start(event) {
    event.preventDefault()
    const data = { field_id: fieldId, crop_name: cropName, start_date: plantingDate, planting_basis: plantingBasis, timezone }
    return mutate((key) => api.startCultivation(data, key), data, true)
  }

  function saveEntry(entry) {
    return mutate((key) => api.logCultivationEvent(plan.id, entry, key), [plan.id, entry], entry.kind === 'finish')
  }

  function selectPlan(id) {
    if (!id) {
      sessionStorage.removeItem('agronexus-plan-history')
      setPlan(null)
      return
    }
    setPlan(null)
    setLoading(true)
    setError('')
    api.getCultivationPlan(id).then((saved) => {
      if (saved.status === 'finished') sessionStorage.setItem('agronexus-plan-history', saved.id)
      else sessionStorage.removeItem('agronexus-plan-history')
      setPlan(saved)
    }).catch((err) => setError(err.message)).finally(() => setLoading(false))
  }

  const field = fields?.find((item) => item.field_id === fieldId)
  const stages = plan?.guidance?.stages ?? []
  const observedStage = stages.find((item) => item.id === plan?.stage)
  const activeEntry = history.find((entry) => entry.status === 'active')
  // A field read must finish successfully before the form is shown.
  const canStart = field?.active && fieldReady && !activeEntry && !plan && !loading

  return (
    <div className="page-card-container cultivation-plan">
      <section className="wireframe-card">
        <h1>Crop management plan</h1>
        {!fields && !error && <p role="status">Loading your fields…</p>}
        {error && (
          <div className="alert-box" role="alert">
            {error}{' '}
            <button className="secondary-cta" type="button" disabled={busy || loading} onClick={() => {
              setError('')
              if (!fields) setFieldsRetry(fieldsRetry + 1)
              else { setLoading(true); setFieldReady(false); setPlan(null); setRetry(retry + 1) }
            }}>Reload</button>
          </div>
        )}
        {fields?.length === 0 && (
          <p>Save a field in your account before starting a cultivation.{' '}
            <button type="button" className="secondary-cta" onClick={onFarmSetup}>Set up a field</button>
          </p>
        )}
        {!!fields?.length && (
          <div className="auth-form">
            <label>Field
              <select value={fieldId} disabled={busy || loading} onChange={(e) => {
                if (e.target.value === fieldId) return
                setFieldReady(false)
                setFieldId(e.target.value); setPlan(null); setHistory([]); setError(''); setLoading(true)
              }}>
                {fields.map((item) => <option key={item.field_id} value={item.field_id}>{item.label}</option>)}
              </select>
            </label>
            {!!history.length && (
              <label>Cultivation
                <select disabled={busy || loading} value={plan?.id ?? ''} onChange={(e) => selectPlan(e.target.value)}>
                  <option value="" disabled={!!activeEntry}>{activeEntry ? 'Select a cultivation' : 'Start another cultivation'}</option>
                  {history.map((entry) => <option key={entry.id} value={entry.id}>{entry.crop_name} · {entry.start_date} · {entry.status}</option>)}
                </select>
              </label>
            )}
          </div>
        )}
        {loading && <p role="status">Loading cultivation…</p>}
        {canStart && (
          <form className="auth-form" onSubmit={start}>
            <h2>Start a cultivation</h2>
            <label>Crop<input required maxLength={100} value={cropName} onChange={(e) => setCropName(e.target.value)} /></label>
            <label>Planting date<input type="date" required max={todayIn(timezone)} value={plantingDate} onChange={(e) => setPlantingDate(e.target.value)} /></label>
            <label>Planting basis
              <select value={plantingBasis} onChange={(e) => setPlantingBasis(e.target.value)}>
                <option value="transplanting">Field transplanting</option>
                <option value="sowing">Sowing</option>
              </select>
            </label>
            <label>Timezone<input required maxLength={64} value={timezone} onChange={(e) => setTimezone(e.target.value)} /></label>
            <div>
              <button className="primary-cta" type="submit" disabled={busy}>Confirm planting</button>{' '}
              <button className="secondary-cta" type="button" onClick={onCropSelection}>View crop recommendations</button>
            </div>
          </form>
        )}
      </section>

      {plan?.field_id === fieldId && (
        <>
          <section className="wireframe-card">
            <h2>{plan.crop_name} · {plan.status === 'active' ? 'Active cultivation' : 'Season closed'}</h2>
            <p>{plan.planting_basis === 'sowing' ? 'Sown' : 'Transplanted'} {plan.start_date} · {plan.timezone}</p>
            <p>Observed stage: {observedStage?.label ?? 'Awaiting observation'}</p>
            {plan.guidance ? (
              <>
                <h3>General cultivation guidance</h3>
                <p>{plan.guidance.state} reference. Plot-specific amounts require verified field measurements.</p>
                {plan.guidance.sections.map((section) => (
                  <div key={section.title}><h4>{section.title}</h4><p>{section.text}</p></div>
                ))}
                <ul>{plan.guidance.sources.map((source) => (
                  <li key={source.url}><a href={source.url} target="_blank" rel="noreferrer">{source.title}</a></li>
                ))}</ul>
              </>
            ) : <p role="status">A crop-specific plan is unavailable for this crop and region. Your planting and diary are saved.</p>}
          </section>
          {!!plan.tasks.length && (
            <section className="wireframe-card">
              <h3>Stage tasks</h3>
              {stages.map((stage) => (
                <div key={stage.id}>
                  <h4>{stage.label}</h4>
                  <ul>
                    {plan.tasks.filter((task) => task.stage === stage.id).map((task) => (
                      <li key={task.task_id}>
                        {task.label}{' '}
                        {task.earliest_date && <small>{task.earliest_date} to {task.latest_date}{' '}</small>}
                        {task.completed_on ? <small>Completed {task.completed_on}</small> : plan.status === 'active' && (
                          <button className="secondary-cta" type="button" disabled={busy} onClick={() =>
                            saveEntry({ kind: 'task', task_id: task.task_id, happened_on: todayIn(plan.timezone) })
                          }>Mark done</button>
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </section>
          )}
          <section className="wireframe-card">
            <h3>Field diary</h3>
            {plan.status === 'active' && <DiaryEntry key={plan.id} plan={plan} onSave={saveEntry} busy={busy} />}
            {!plan.events.length && <p>No diary entries yet.</p>}
            <ul>
              {plan.events.map((event) => (
                <li key={event.event_id}>
                  <strong>{eventLabels[event.kind]}</strong> · {event.happened_on}
                  {event.stage && ` · ${stages.find((item) => item.id === event.stage)?.label ?? event.stage}`}
                  {event.task_id && ` · ${plan.tasks.find((item) => item.task_id === event.task_id)?.label ?? event.task_id}`}
                  {event.related_event_id && ` · After: ${plan.events.find((item) => item.event_id === event.related_event_id)?.memo ?? 'recorded intervention'}`}
                  {event.memo && <p>{event.memo}</p>}
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  )
}
