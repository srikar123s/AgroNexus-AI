import { useEffect, useRef, useState } from 'react'
import { ArrowRight, BookOpen, CalendarDays, Camera, Check, ClipboardList, Plus, Sprout } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { PageHeading } from './Workspace'
import CropCare from './CropCare'

const eventLabels = {
  observation: 'What I noticed', intervention: 'Work I did', outcome: 'What changed afterward',
  stage: 'How the crop is growing', harvest: 'What I harvested', finish: 'Close this season',
  task: 'Task completed',
}

const diaryPrompts = {
  observation: 'What did you see? For example, leaves turning yellow in one corner of the field.',
  intervention: 'What did you do? For example, cleared weeds around the young plants.',
  outcome: 'What changed after the work? You can also say if nothing changed.',
  stage: 'Add a note if you like, for example where you saw the first flowers.',
  harvest: 'What did you pick or cut today? Include the amount and unit if you know them.',
  finish: 'Add a short note about why this season is ending.',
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
  const [notice, setNotice] = useState('')
  const stages = plan.guidance?.stages ?? []
  const interventions = plan.events.filter((entry) => entry.kind === 'intervention')
  const followedWork = kind === 'outcome' ? interventions.find((entry) => entry.event_id === target) : undefined

  async function submit(event) {
    event.preventDefault()
    setNotice('')
    const entry = { kind, happened_on: date, memo }
    if (kind === 'stage') entry.stage = target
    if (kind === 'outcome') entry.related_event_id = target
    if (await onSave(entry)) {
      setMemo('')
      setTarget('')
      if (kind !== 'finish') setNotice('Note saved to your field diary.')
    }
  }

  return (
    <form className="form-stack diary-form" onSubmit={submit}>
      <h3>Add a note</h3>
      <div className="form-grid">
        <label>What are you recording?
          <select value={kind} onChange={(event) => { setKind(event.target.value); setTarget(''); setNotice('') }}>
            {Object.entries(eventLabels)
              .filter(([value]) => value !== 'task' && (value !== 'stage' || stages.length) && (value !== 'outcome' || interventions.length))
              .map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
        <label>When did it happen?<input type="date" required min={followedWork?.happened_on ?? plan.start_date} max={todayIn(plan.timezone)} value={date} onChange={(event) => setDate(event.target.value)} /></label>
      </div>
      {kind === 'intervention' && <p className="field-help">After saving the work, you can come back and choose “What changed afterward.”</p>}
      {kind === 'stage' && (
        <label>What stage is the crop at?
          <select required value={target} onChange={(event) => setTarget(event.target.value)}>
            <option value="">Select a stage</option>
            {stages.map((stage) => <option key={stage.id} value={stage.id}>{stage.label}</option>)}
          </select>
        </label>
      )}
      {kind === 'outcome' && (
        <label>Which work are you following up on?
          <select required value={target} onChange={(event) => setTarget(event.target.value)}>
            <option value="">Choose work from your diary</option>
            {interventions.map((item) => <option key={item.event_id} value={item.event_id}>{formatDate(item.happened_on)} · {item.memo}</option>)}
          </select>
        </label>
      )}
      <label>
        <span>{kind === 'stage' ? 'Notes (optional)' : 'Your note'}</span>
        <small className="field-help" id="diary-note-help">{diaryPrompts[kind]}</small>
        <textarea required={kind !== 'stage'} maxLength={2000} value={memo} onChange={(event) => { setMemo(event.target.value); setNotice('') }} aria-describedby="diary-note-help" />
      </label>
      {kind === 'finish' && <p className="notice notice-caution">Close this season when you’re done growing this crop. Your notes stay in your season history, and you can start a new planting on this field.</p>}
      <div className="form-actions">
        <button className="btn btn-primary" type="submit" disabled={busy}>
          {busy ? 'Saving…' : kind === 'finish' ? 'Close season and save notes' : 'Save note'}
        </button>
        {notice && <span className="notice-success" role="status"><Check size={16} aria-hidden="true" /> {notice}</span>}
      </div>
    </form>
  )
}

function PrecisionAdvisoryPanel({ plan, onTasksSynced }) {
  const [advisory, setAdvisory] = useState(null)
  const [loading, setLoading] = useState(false)
  const [syncing, setSyncing] = useState(false)
  const [syncMsg, setSyncMsg] = useState('')
  const [advError, setAdvError] = useState('')

  useEffect(() => {
    if (!plan?.id || plan.status !== 'active') {
      setAdvisory(null)
      return
    }
    let current = true
    setLoading(true)
    setAdvError('')
    api.getPrecisionAdvisory(plan.id).then((data) => {
      if (current) setAdvisory(data)
    }).catch((err) => {
      if (current) setAdvError(err.message)
    }).finally(() => {
      if (current) setLoading(false)
    })
    return () => { current = false }
  }, [plan?.id, plan?.status])

  if (!plan || plan.status !== 'active') return null

  async function syncTasks() {
    if (syncing) return
    setSyncing(true)
    setSyncMsg('')
    setAdvError('')
    try {
      const res = await api.syncPrecisionTasks(plan.id)
      setSyncMsg(
        res.added_count > 0
          ? `Added ${res.added_count} advisory task(s) to Tasks (${res.skipped_existing_count} already present).`
          : 'All recommended advisory tasks are already in your Tasks list.',
      )
      if (onTasksSynced) await onTasksSynced()
    } catch (err) {
      setAdvError(err.message)
    } finally {
      setSyncing(false)
    }
  }

  const irr = advisory?.irrigation
  const fert = advisory?.fertilizer
  const risk = advisory?.risk_assessment
  const dem = irr?.crop_water_demand

  return (
    <section className="panel form-stack" aria-label="Precision crop advisory">
      <div className="panel-title">
        <span className="panel-icon"><Sprout size={19} /></span>
        <h2>Precision advisory (irrigation, nutrients &amp; risks)</h2>
      </div>
      {loading && <p className="muted" role="status">Loading crop-stage water, nutrient, and risk guidance…</p>}
      {advError && <p className="notice notice-error" role="alert">{advError}</p>}
      {advisory && (
        <>
          <div className="form-grid">
            <div>
              <strong>Growth stage</strong>
              <p className="muted">
                {String(irr?.growth_stage?.estimated_growth_stage || 'unknown').replaceAll('_', ' ')}
                {irr?.growth_stage?.days_after_planting != null ? ` (day ${irr.growth_stage.days_after_planting})` : ''}
                {irr?.growth_stage?.crop_coefficient_kc != null ? ` · Kc ${irr.growth_stage.crop_coefficient_kc}` : ''}
              </p>
            </div>
            <div>
              <strong>Irrigation (7-day estimate)</strong>
              <p className="muted">
                {dem?.etc_mm != null
                  ? `ETc ${dem.etc_mm} mm (${dem.etc_m3_for_area} m³ / ${Number(dem.etc_litres_for_area).toLocaleString('en-IN')} L)`
                  : 'ETc unavailable (missing ET0 or Kc)'}
                {dem?.net_irrigation_requirement_mm != null ? ` · Net deficit: ${dem.net_irrigation_requirement_mm} mm` : ''}
              </p>
              <small className="field-help">{irr?.advice_summary}</small>
            </div>
            <div>
              <strong>Nutrient &amp; soil status (Level {fert?.recommendation_level ?? 4})</strong>
              <p className="muted">
                {fert?.product_estimate
                  ? `Urea ${fert.product_estimate.commercial_product_kg_for_area.urea_46pct_N} kg · DAP ${fert.product_estimate.commercial_product_kg_for_area.dap_18N_46P2O5} kg · MOP ${fert.product_estimate.commercial_product_kg_for_area.mop_60pct_K2O} kg`
                  : 'Plot soil test needed for tailored nutrient plan'}
              </p>
              {fert?.estimated_fertilizer_cost?.available && (
                <small className="field-help">
                  Est. fertilizer input cost: ₹{Number(fert.estimated_fertilizer_cost.estimated_nutrient_management_inr_for_area).toLocaleString('en-IN')} (official MRP/NBS; not total cultivation cost).
                </small>
              )}
              <small className="field-help">pH status: {String(fert?.soil_evidence?.ph_status || 'unknown').replaceAll('_', ' ')}</small>
            </div>
            <div>
              <strong>Cultivation risks ({risk?.overall_severity || 'low'})</strong>
              <p className="muted">
                {risk?.risks?.length
                  ? risk.risks.slice(0, 3).map((r) => `${r.risk_type.replaceAll('_', ' ')} (${r.severity})`).join(' · ')
                  : 'No active high/moderate indicator flags.'}
              </p>
            </div>
          </div>
          <div className="form-actions">
            <button className="btn btn-secondary" type="button" disabled={syncing} onClick={syncTasks}>
              <Plus size={16} /> {syncing ? 'Syncing tasks…' : 'Sync advisory tasks'}
            </button>
            {syncMsg && <span className="notice-success" role="status"><Check size={16} /> {syncMsg}</span>}
          </div>
          <small className="field-help">
            Indicator-based guidance only (not guaranteed yield, calibrated failure probability, or a bulk prescription without local KVK verification).
          </small>
        </>
      )}
    </section>
  )
}

function HarvestFeedback({ plan, field, busy, onRecordHarvest }) {
  const defaultArea = field?.area_hectares ? String(Number((field.area_hectares / 0.40468564224).toFixed(2))) : '1.0'
  const [area, setArea] = useState(defaultArea)
  const [production, setProduction] = useState('')
  const [unit, setUnit] = useState('tonnes')
  const [harvestDate, setHarvestDate] = useState(() => todayIn(plan.timezone))
  const [notes, setNotes] = useState('')
  const [result, setResult] = useState(null)

  async function submit(event) {
    event.preventDefault()
    const key = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('')
    const res = await onRecordHarvest({
      actual_planted_crop: plan.crop_name,
      harvested_area_acres: Number(area),
      actual_production: Number(production),
      production_unit: unit,
      harvest_date: harvestDate,
      execution_confirmed: true,
      notes,
    }, key)
    if (res) {
      setResult(res)
      setProduction('')
      setNotes('')
    }
  }

  return (
    <form className="panel form-stack" onSubmit={submit}>
      <div className="panel-title"><span className="panel-icon"><Check size={19} /></span><h2>Record harvest yield</h2></div>
      <p className="muted">Record what you harvested for {plan.crop_name}. AgroNexus keeps harvest units separate and uses compatible harvests to improve future crop comparisons.</p>
      <div className="form-grid">
        <label>Harvested area (acres)
          <input type="number" step="0.01" min="0.05" required value={area} onChange={(e) => setArea(e.target.value)} disabled={busy} />
        </label>
        <label>Actual harvest
          <input type="number" step="0.01" min="0" required placeholder="e.g. 4.2" value={production} onChange={(e) => setProduction(e.target.value)} disabled={busy} />
        </label>
        <label>Unit
          <select value={unit} onChange={(e) => setUnit(e.target.value)} disabled={busy}>
            <option value="tonnes">Tonnes</option>
            <option value="quintals">Quintals</option>
            <option value="kg">Kilograms (kg)</option>
            <option value="nuts">Nuts</option>
            <option value="bales">Bales</option>
          </select>
        </label>
        <label>Harvest date
          <input type="date" required min={plan.start_date} max={todayIn(plan.timezone)} value={harvestDate} onChange={(e) => setHarvestDate(e.target.value)} disabled={busy} />
        </label>
      </div>
      <label>Harvest notes (optional)
        <input maxLength={500} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Rainfall, pests, or grain quality notes" disabled={busy} />
      </label>
      <div className="form-actions">
        <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Saving harvest…' : 'Save harvest result'}</button>
      </div>
      {result && (
        <p className="notice notice-success" role="status">
          Harvest revision #{result.revision} recorded.{' '}
          {result.learning?.relationship_updated
            ? 'Added to crop history to refine future recommendations.'
            : 'Saved to season history (kept separate until a matching recommendation link is available).'}
        </p>
      )}
    </form>
  )
}

function StartCultivation({ fieldId, selectedCrop, selectedDecisionBatchId, onStart, busy, onCropSelection }) {
  const [form, setForm] = useState({
    crop_name: selectedCrop, start_date: '', planting_basis: '', timezone: 'Asia/Kolkata',
  })
  const update = (event) => setForm({ ...form, [event.target.name]: event.target.value })

  return (
    <form className="panel form-stack planting-form" onSubmit={(event) => {
      event.preventDefault()
      onStart({ field_id: fieldId, ...form, decision_batch_id: selectedDecisionBatchId || null })
    }}>
      <div className="panel-title"><span className="panel-icon"><Plus size={19} /></span><h2>Record a planting</h2></div>
      <p className="muted">Fill this in once you’ve planted. AgroNexus will open a diary for this crop and show any growing guide available for your area.</p>
      <div className="form-grid">
        <label>What did you plant?<input name="crop_name" required maxLength={100} value={form.crop_name} onChange={update} placeholder="e.g. Tomato" /></label>
        <label>When did you plant?<input name="start_date" type="date" required max={todayIn(form.timezone)} value={form.start_date} onChange={update} /></label>
        <label>How did you plant it?
          <select name="planting_basis" required value={form.planting_basis} onChange={update}>
            <option value="">Choose how you planted</option>
            <option value="sowing">I sowed seeds</option>
            <option value="transplanting">I moved seedlings into the field</option>
          </select>
        </label>
      </div>
      <details className="field-coordinates">
        <summary>Time zone <span className="optional">· India by default</span></summary>
        <label onInvalid={(event) => { event.currentTarget.closest('details').open = true }}>Time zone<input name="timezone" required maxLength={64} value={form.timezone} onChange={update} /></label>
      </details>
      <div className="form-actions">
        <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Saving planting…' : 'Save planting'} <ArrowRight size={17} /></button>
        <button className="text-button" type="button" onClick={onCropSelection}>Still deciding? Find a crop</button>
      </div>
    </form>
  )
}

function Tasks({ plan, stages, busy, onSave }) {
  return (
    <section className="panel form-stack">
      <div className="panel-title"><span className="panel-icon"><ClipboardList size={19} /></span><h2>Crop tasks</h2></div>
      {!plan.tasks.length && <p className="muted">There are no suggested tasks for this crop here yet. Use the field diary to record the work you do.</p>}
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
      {!plan.events.length && <p className="muted">Your saved notes will appear here.</p>}
      {plan.events.length > 0 && <ol className="diary-list">
        {plan.events.map((entry) => (
          <li key={entry.event_id}>
            <div><strong>{entry.kind === 'finish' ? 'Season closed' : eventLabels[entry.kind]}</strong><time dateTime={entry.happened_on}>{formatDate(entry.happened_on)}</time></div>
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
      <div className="panel-title"><span className="panel-icon"><Sprout size={19} /></span><h2>Growing guide</h2></div>
      {plan.guidance ? <>
        <p className="muted">General guidance for {plan.guidance.state}. Ask a local adviser about amounts for your field.</p>
        <div className="guidance-grid">
          {plan.guidance.sections.map((section) => <article key={section.title}><h3>{section.title}</h3><p>{section.text}</p></article>)}
        </div>
        <div className="guidance-sources">
          <h3>Sources</h3>
          {plan.guidance.sources.map((source) => <a key={source.url} href={source.url} target="_blank" rel="noreferrer">{source.title}</a>)}
        </div>
      </> : <p className="muted">We don’t have a growing guide for this crop in your area yet. You can still save notes about your crop in the field diary.</p>}
    </section>
  )
}

const sections = [
  { id: 'tasks', title: 'Tasks', icon: ClipboardList },
  { id: 'diary', title: 'Field diary', icon: BookOpen },
  { id: 'guidance', title: 'Growing guide', icon: Sprout },
  { id: 'care', title: 'Next step', icon: ArrowRight },
]

export default function CultivationPlan({ field, preferredSection, selectedCrop, selectedDecisionBatchId, onCultivationStarted, onFarmSetup, onCropSelection, onCheckPhoto, onOpenAdvisor }) {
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
      setSection(preferredSection || (loaded?.tasks.length ? 'tasks' : 'diary'))
    }).catch((err) => {
      if (current) setError(err.message)
    }).finally(() => {
      if (current) setLoading(false)
    })
    return () => { current = false }
  }, [fieldId, openingFromCropFinder, preferredSection, retry])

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
    const message = { finish: 'Season closed. Your notes are saved.', task: 'Task marked done.' }[entry.kind] ?? ''
    return mutate((key) => api.logCultivationEvent(plan.id, entry, key), [plan.id, entry],
      message)
  }

  const activeEntry = history?.find((entry) => entry.status === 'active')
  const stages = plan?.guidance?.stages ?? []
  const stage = stages.find((item) => item.id === plan?.stage)

  return (
    <div className="page-stack">
      <PageHeading title="My crop" description={field ? field.name : 'Save your planting, see what to do, and keep notes.'} />
      {!field && <section className="panel form-stack"><h2>Add your field first</h2><p className="muted">Your planting and notes are saved against the field where you grow the crop.</p>
        <div><button className="btn btn-primary" type="button" onClick={onFarmSetup}>Add a field <ArrowRight size={17} /></button></div>
      </section>}
      {error && <div className="notice notice-error" role="alert"><p>{error}</p>{!history && <button className="text-button" type="button" onClick={() => {
        setError('')
        setLoading(true)
        setRetry((value) => value + 1)
      }}>Retry</button>}</div>}
      {saved && <p className="notice notice-success" role="status"><Check size={17} /> {saved}</p>}
      {activeEntry && selectedCrop && activeEntry.crop_name !== selectedCrop && (
        <p className="notice" role="status">You’re already growing {activeEntry.crop_name} on this field. To record {selectedCrop}, choose another field or close this season once it’s finished.</p>
      )}
      {loading && <p className="panel loading" role="status">Loading your planting…</p>}
      {history?.some((entry) => entry.status === 'finished') && <div className="panel season-picker">
        <label>Choose a season<select disabled={busy || loading} value={viewId ?? ''} onChange={(event) => selectPlan(event.target.value)}>
          <option value="" disabled={!!activeEntry}>{activeEntry ? 'Choose a season' : 'Record a new planting'}</option>
          {history.map((entry) => <option key={entry.id} value={entry.id}>{entry.crop_name} · {formatDate(entry.start_date)} · {entry.status === 'active' ? 'Growing' : 'Closed'}</option>)}
        </select></label>
      </div>}
      {history && !loading && field.active && !plan && !activeEntry && <StartCultivation fieldId={fieldId} selectedCrop={selectedCrop} selectedDecisionBatchId={selectedDecisionBatchId} onStart={start} busy={busy} onCropSelection={onCropSelection} />}
      {history && !loading && !field.active && !plan && <p className="panel muted">Choose an active field to record a new planting.</p>}
      {plan && !loading && <>
        <section className="panel season-summary">
          <span className="panel-icon"><CalendarDays size={23} /></span>
          <div><h2>{plan.crop_name}</h2><p>Planted {formatDate(plan.start_date)}{stage && ' · ' + stage.label}</p></div>
          <span className="status-tag">{plan.status === 'active' ? 'Growing' : 'Season closed'}</span>
          {plan.status === 'active' && <div className="form-actions season-actions">
            <button className="btn btn-secondary" type="button" onClick={() => onCheckPhoto(plan)}><Camera size={17} /> Check a plant photo</button>
            {section !== 'diary' && <button className="btn btn-secondary" type="button" onClick={() => setSection('diary')}>Add a field note</button>}
          </div>}
        </section>
        <PrecisionAdvisoryPanel plan={plan} onTasksSynced={async () => {
          const updated = await api.getCultivationPlan(plan.id)
          display(updated)
        }} />
        <div className="section-selector" role="group" aria-label="My crop sections">
          {sections.map(({ id, title, icon: Icon }) => (
            <button key={id} type="button" aria-pressed={section === id} onClick={() => setSection(id)}><Icon size={17} /> {title}</button>
          ))}
        </div>
        {section === 'tasks' && <Tasks plan={plan} stages={stages} busy={busy} onSave={saveEntry} />}
        {section === 'diary' && <>
          <HarvestFeedback plan={plan} field={field} busy={busy} onRecordHarvest={async (payload, key) => {
            try {
              const res = await api.submitCultivationHarvest(plan.id, payload, key)
              const refreshed = await api.getCultivationPlan(plan.id)
              display(refreshed)
              return res
            } catch (err) {
              setError(err.message)
              return null
            }
          }} />
          <Diary plan={plan} stages={stages} busy={busy} onSave={saveEntry} />
        </>}
        {section === 'guidance' && <Guidance plan={plan} />}
        {section === 'care' && <CropCare key={plan.id} plan={plan} onDiary={() => setSection('diary')}
          onPhoto={() => onCheckPhoto(plan)} onOpenAdvisor={onOpenAdvisor} onDiaryChange={async () => {
            const updated = await api.getCultivationPlan(plan.id)
            setPlan((current) => current?.id === updated.id ? updated : current)
          }} />}
      </>}
    </div>
  )
}
