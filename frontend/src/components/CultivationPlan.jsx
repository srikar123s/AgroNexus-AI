import { useEffect, useRef, useState } from 'react'
import { ArrowRight, BookOpen, CalendarDays, Check, ClipboardList, Plus, Sprout } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { PageHeading } from './Workspace'

const eventLabels = {
  stage: 'Growth stage', task: 'Task completed', observation: 'Field observation',
  intervention: 'Intervention performed', outcome: 'Outcome observed', harvest: 'Harvest',
  finish: 'Cultivation finished',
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
    <form className="form-stack diary-form" onSubmit={submit}>
      <h3>Add an entry</h3>
      <div className="form-grid">
        <label>Entry type
          <select value={kind} onChange={(event) => { setKind(event.target.value); setTarget('') }}>
            {Object.entries(eventLabels)
              .filter(([value]) => value !== 'task' && (value !== 'stage' || stages.length) && (value !== 'outcome' || interventions.length))
              .map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
        <label>Date<input type="date" required min={plan.start_date} max={todayIn(plan.timezone)} value={date} onChange={(event) => setDate(event.target.value)} /></label>
      </div>
      {kind === 'stage' && (
        <label>Observed stage
          <select required value={target} onChange={(event) => setTarget(event.target.value)}>
            <option value="">Select a stage</option>
            {stages.map((stage) => <option key={stage.id} value={stage.id}>{stage.label}</option>)}
          </select>
        </label>
      )}
      {kind === 'outcome' && (
        <label>Intervention
          <select required value={target} onChange={(event) => setTarget(event.target.value)}>
            <option value="">Select the action performed</option>
            {interventions.map((item) => <option key={item.event_id} value={item.event_id}>{item.happened_on} · {item.memo}</option>)}
          </select>
        </label>
      )}
      <label>{kind === 'finish' ? 'Closing notes' : 'What happened?'}
        <textarea required={kind !== 'stage'} maxLength={2000} value={memo} onChange={(event) => setMemo(event.target.value)} />
      </label>
      {kind === 'finish' && <p className="notice">Finishing archives this cultivation and makes the field available for a new planting.</p>}
      <div><button className="btn btn-primary" type="submit" disabled={busy}>
        {busy ? 'Saving…' : kind === 'finish' ? 'Finish cultivation' : 'Save diary entry'}
      </button></div>
    </form>
  )
}

function StartCultivation({ fieldId, selectedCrop, onStart, busy, onCropSelection }) {
  const [form, setForm] = useState({
    crop_name: selectedCrop, start_date: '', planting_basis: 'transplanting', timezone: 'Asia/Kolkata',
  })
  const update = (event) => setForm({ ...form, [event.target.name]: event.target.value })

  return (
    <form className="panel form-stack planting-form" onSubmit={(event) => {
      event.preventDefault()
      onStart({ field_id: fieldId, ...form })
    }}>
      <div className="panel-title"><span className="panel-icon"><Plus size={19} /></span><h2>Start a cultivation</h2></div>
      <div className="form-grid">
        <label>Crop<input name="crop_name" required maxLength={100} value={form.crop_name} onChange={update} placeholder="e.g. Tomato" /></label>
        <label>Planting date<input name="start_date" type="date" required max={todayIn(form.timezone)} value={form.start_date} onChange={update} /></label>
        <label>Planting basis
          <select name="planting_basis" value={form.planting_basis} onChange={update}>
            <option value="transplanting">Field transplanting</option>
            <option value="sowing">Sowing</option>
          </select>
        </label>
        <label>Timezone<input name="timezone" required maxLength={64} value={form.timezone} onChange={update} /></label>
      </div>
      <div className="form-actions">
        <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Saving planting…' : 'Confirm planting'} <ArrowRight size={17} /></button>
        <button className="text-button" type="button" onClick={onCropSelection}>Compare crops</button>
      </div>
    </form>
  )
}

function Tasks({ plan, stages, busy, onSave }) {
  return (
    <section className="panel form-stack">
      <div className="panel-title"><span className="panel-icon"><ClipboardList size={19} /></span><h2>Stage tasks</h2></div>
      {!plan.tasks.length && <p className="muted">There are no tasks for this cultivation.</p>}
      {stages.map((stage) => {
        const items = plan.tasks.filter((task) => task.stage === stage.id)
        if (!items.length) return null
        return <div className="task-group" key={stage.id}>
          <h3>{stage.label}</h3>
          <ul className="task-list">
            {items.map((task) => (
              <li key={task.task_id}>
                <div><strong>{task.label}</strong>
                  {task.earliest_date && <small>{formatDate(task.earliest_date)} to {formatDate(task.latest_date)}</small>}
                </div>
                {task.completed_on ? <span className="status-tag"><Check size={14} /> {formatDate(task.completed_on)}</span>
                  : plan.status === 'active' && <button className="btn btn-secondary btn-compact" type="button" disabled={busy}
                    onClick={() => onSave({ kind: 'task', task_id: task.task_id, happened_on: todayIn(plan.timezone) })}>
                    Mark done<span className="sr-only">: {task.label}</span>
                  </button>}
              </li>
            ))}
          </ul>
        </div>
      })}
    </section>
  )
}

function Diary({ plan, stages, busy, onSave }) {
  return (
    <section className="panel form-stack">
      <div className="panel-title"><span className="panel-icon"><BookOpen size={19} /></span><h2>Field diary</h2></div>
      {plan.status === 'active' && <DiaryEntry key={plan.id} plan={plan} busy={busy} onSave={onSave} />}
      {!plan.events.length && <p className="muted">No diary entries yet.</p>}
      {plan.events.length > 0 && <ol className="diary-list">
        {plan.events.map((entry) => (
          <li key={entry.event_id}>
            <div><strong>{eventLabels[entry.kind]}</strong><time dateTime={entry.happened_on}>{formatDate(entry.happened_on)}</time></div>
            {entry.stage && <p>{stages.find((stage) => stage.id === entry.stage)?.label ?? entry.stage}</p>}
            {entry.task_id && <p>{plan.tasks.find((task) => task.task_id === entry.task_id)?.label}</p>}
            {entry.related_event_id && <p className="muted">After {plan.events.find((item) => item.event_id === entry.related_event_id)?.memo ?? 'a recorded intervention'}</p>}
            {entry.memo && <p>{entry.memo}</p>}
          </li>
        ))}
      </ol>}
    </section>
  )
}

function Guidance({ plan }) {
  return (
    <section className="panel form-stack">
      <div className="panel-title"><span className="panel-icon"><Sprout size={19} /></span><h2>Cultivation guidance</h2></div>
      {plan.guidance ? <>
        <p className="muted">Reference for {plan.guidance.state}. Use verified field measurements for plot-specific quantities.</p>
        <div className="guidance-grid">
          {plan.guidance.sections.map((section) => <article key={section.title}><h3>{section.title}</h3><p>{section.text}</p></article>)}
        </div>
        <div className="guidance-sources">
          <h3>Sources</h3>
          {plan.guidance.sources.map((source) => <a key={source.url} href={source.url} target="_blank" rel="noreferrer">{source.title}</a>)}
        </div>
      </> : <p className="muted">A crop-specific plan is unavailable for this crop and region. You can still record field work, observations, and harvests in your diary.</p>}
    </section>
  )
}

const sections = [
  { id: 'tasks', title: 'Stage tasks', icon: ClipboardList },
  { id: 'diary', title: 'Field diary', icon: BookOpen },
  { id: 'guidance', title: 'Guidance', icon: Sprout },
]

export default function CultivationPlan({ field, selectedCrop, onCultivationStarted, onFarmSetup, onCropSelection }) {
  const fieldId = field?.field_id
  const [openingFromCropFinder] = useState(() => Boolean(selectedCrop))
  const [history, setHistory] = useState(null)
  const [viewId, setViewId] = useState(null)
  const [plan, setPlan] = useState(null)
  const [section, setSection] = useState('tasks')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(!!fieldId)
  const [retry, setRetry] = useState(0)
  const [busy, setBusy] = useState(false)
  const [saved, setSaved] = useState('')
  const pending = useRef(null)
  const writing = useRef(false)

  useEffect(() => {
    if (!fieldId) return
    let current = true
    api.listCultivations(fieldId).then(async (entries) => {
      if (!current) return
      const remembered = sessionStorage.getItem('agronexus-plan-history')
      const preferred = !openingFromCropFinder && entries.find(({ id }) => id === remembered)
      const next = preferred || entries.find((entry) => entry.status === 'active')
      const loaded = next ? await api.getCultivationPlan(next.id) : null
      if (!current) return
      setHistory(entries)
      setPlan(loaded)
      setViewId(loaded?.id ?? null)
      setSection(loaded?.tasks.length ? 'tasks' : 'diary')
    }).catch((err) => {
      if (current) setError(err.message)
    }).finally(() => {
      if (current) setLoading(false)
    })
    return () => { current = false }
  }, [fieldId, openingFromCropFinder, retry])

  function display(updated) {
    setPlan(updated)
    setViewId(updated?.id ?? null)
    if (updated?.status === 'finished') sessionStorage.setItem('agronexus-plan-history', updated.id)
    else sessionStorage.removeItem('agronexus-plan-history')
  }

  async function selectPlan(id) {
    setError('')
    setSaved('')
    if (!id) {
      display(null)
      return
    }
    setLoading(true)
    try {
      const updated = await api.getCultivationPlan(id)
      display(updated)
      setSection(updated.tasks.length ? 'tasks' : 'diary')
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function mutate(operation, identity, message) {
    if (writing.current) return false
    writing.current = true
    setBusy(true)
    setError('')
    setSaved('')
    const signature = JSON.stringify(identity)
    if (pending.current?.signature !== signature) {
      const key = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('')
      pending.current = { signature, key }
    }
    try {
      const updated = await operation(pending.current.key)
      pending.current = null
      display(updated)
      const next = { id: updated.id, crop_name: updated.crop_name, start_date: updated.start_date, status: updated.status }
      setHistory((items) => items.some((item) => item.id === next.id)
        ? items.map((item) => item.id === next.id ? next : item)
        : [next, ...items])
      setSaved(message)
      return updated
    } catch (err) {
      setError(err.message)
      return false
    } finally {
      setBusy(false)
      writing.current = false
    }
  }

  async function start(data) {
    const updated = await mutate((key) => api.startCultivation(data, key), data, 'Planting saved.')
    if (updated) {
      setSection(updated.tasks.length ? 'tasks' : 'diary')
      onCultivationStarted()
    }
  }

  function saveEntry(entry) {
    return mutate((key) => api.logCultivationEvent(plan.id, entry, key), [plan.id, entry],
      entry.kind === 'finish' ? 'Cultivation finished.' : 'Diary updated.')
  }

  const activeEntry = history?.find((entry) => entry.status === 'active')
  const stages = plan?.guidance?.stages ?? []
  const stage = stages.find((item) => item.id === plan?.stage)

  return (
    <div className="page-stack">
      <PageHeading title="Cultivation" description={field ? [field.name, field.farm.name].join(' · ') : 'Manage planting, field work, and harvest for a saved field.'} />
      {!field && <section className="panel form-stack"><h2>Choose a field first</h2><p className="muted">Save a field before you start a cultivation.</p>
        <div><button className="btn btn-primary" type="button" onClick={onFarmSetup}>Set up a field <ArrowRight size={17} /></button></div>
      </section>}
      {error && <div className="notice notice-error" role="alert"><p>{error}</p>{!history && <button className="text-button" type="button" onClick={() => {
        setError('')
        setLoading(true)
        setRetry((value) => value + 1)
      }}>Retry</button>}</div>}
      {saved && <p className="notice notice-success" role="status"><Check size={17} /> {saved}</p>}
      {activeEntry && selectedCrop && activeEntry.crop_name !== selectedCrop && (
        <p className="notice" role="status">This field has an active {activeEntry.crop_name} cultivation. Choose another field or finish that season before starting {selectedCrop}.</p>
      )}
      {loading && <p className="panel loading" role="status">Loading cultivation…</p>}
      {history?.length > 0 && <div className="panel season-picker">
        <label>Cultivation<select disabled={busy || loading} value={viewId ?? ''} onChange={(event) => selectPlan(event.target.value)}>
          <option value="" disabled={!!activeEntry}>{activeEntry ? 'Select a cultivation' : 'Start a new cultivation'}</option>
          {history.map((entry) => <option key={entry.id} value={entry.id}>{entry.crop_name} · {formatDate(entry.start_date)} · {entry.status}</option>)}
        </select></label>
      </div>}
      {history && !loading && field.active && !plan && !activeEntry && <StartCultivation fieldId={fieldId} selectedCrop={selectedCrop} onStart={start} busy={busy} onCropSelection={onCropSelection} />}
      {history && !loading && !field.active && !plan && <p className="panel muted">This field is inactive.</p>}
      {plan && !loading && <>
        <section className="panel season-summary">
          <span className="panel-icon"><CalendarDays size={23} /></span>
          <div><h2>{plan.crop_name}</h2><p>{plan.planting_basis === 'sowing' ? 'Sown' : 'Transplanted'} {formatDate(plan.start_date)} · {stage ? stage.label : 'Stage awaiting observation'}</p></div>
          <span className="status-tag">{plan.status === 'active' ? 'Active season' : 'Season closed'}</span>
        </section>
        <div className="section-selector" role="group" aria-label="Cultivation sections">
          {sections.map(({ id, title, icon: Icon }) => (
            <button key={id} type="button" aria-pressed={section === id} onClick={() => setSection(id)}><Icon size={17} /> {title}</button>
          ))}
        </div>
        {section === 'tasks' && <Tasks plan={plan} stages={stages} busy={busy} onSave={saveEntry} />}
        {section === 'diary' && <Diary plan={plan} stages={stages} busy={busy} onSave={saveEntry} />}
        {section === 'guidance' && <Guidance plan={plan} />}
      </>}
    </div>
  )
}
