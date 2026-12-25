import { useEffect, useRef, useState } from 'react'
import {
  ArrowDownRight, ArrowRight, CalendarDays, Check,
  ChevronRight, CloudSun, LocateFixed, MapPin, Plus, Sprout, Wind,
} from 'lucide-react'
import { api } from '../api'
import { formatCropName, formatDate } from '../format'

const HECTARES_PER_ACRE = 0.40468564224
const amount = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 })

function area(field) {
  return field.area_hectares == null ? 'Area unavailable' : amount.format(field.area_hectares / HECTARES_PER_ACRE) + ' acres'
}

function location(field) {
  return [field.farm.district_name, field.farm.state_name].filter(Boolean).join(', ') || 'Location unavailable'
}

function formatWindowSpan(startIso, endIso) {
  if (!startIso || !endIso) return ''
  const fmt = { hour: 'numeric', minute: '2-digit' }
  return `${new Date(startIso).toLocaleTimeString('en-IN', fmt)} – ${new Date(endIso).toLocaleTimeString('en-IN', fmt)}`
}

export function PageHeading({ title, description }) {
  return (
    <div className="page-heading">
      <div><h1>{title}</h1>{description && <p>{description}</p>}</div>
    </div>
  )
}

function PanelTitle({ icon: Icon, title, status }) {
  return (
    <div className="panel-title">
      <span className="panel-icon"><Icon size={19} aria-hidden="true" /></span>
      <h2>{title}</h2>
      {status && <span className="status-tag">{status}</span>}
    </div>
  )
}

export function Overview({ field, fields, navigate }) {
  const [weather, setWeather] = useState(null)
  const [cultivation, setCultivation] = useState(null)
  const [care, setCare] = useState(null)
  const [advisorOverview, setAdvisorOverview] = useState(null)
  const [followupBusy, setFollowupBusy] = useState('')
  const [followupMessage, setFollowupMessage] = useState('')
  const [followupError, setFollowupError] = useState('')
  const [retry, setRetry] = useState(0)
  const id = field?.field_id
  const latitude = field?.latitude ?? field?.farm.latitude
  const longitude = field?.longitude ?? field?.farm.longitude
  const hasCoordinates = Number.isFinite(latitude) && Number.isFinite(longitude)

  useEffect(() => {
    if (!id) return
    let current = true
    api.getActiveCultivation(id).then(async ({ cultivation: active }) => {
      if (!current) return
      setCultivation({ active })
      if (active) {
        const updates = await api.getCropCare(active.id).catch(() => null)
        if (current) setCare(updates)
      }
    }).catch((err) => {
      if (current) setCultivation({ error: err.message })
    })
    api.getFieldAdvisorOverview(id).then((data) => {
      if (current) setAdvisorOverview(data)
    }).catch(() => {
      if (current) setAdvisorOverview(null)
    })
    return () => { current = false }
  }, [id, retry])

  useEffect(() => {
    if (!hasCoordinates) return
    let current = true
    api.getWeather(latitude, longitude).then((result) => {
      if (current) setWeather(result)
    }).catch(() => {
      if (current) setWeather({ provider_status: 'unavailable' })
    })
    return () => { current = false }
  }, [hasCoordinates, latitude, longitude, retry])

  const active = cultivation?.active
  const currentWeather = ['live', 'cached'].includes(weather?.provider_status)
  const completed = active?.tasks.filter((task) => task.completed_on).length
  const taskCount = active?.tasks.length
  const latest = active?.events[0]
  const checkingCrop = field && !cultivation
  const nextPage = !field ? 'fields' : active || cultivation?.error ? 'cultivation' : 'crops'
  const today = active && new Intl.DateTimeFormat('sv-SE', { timeZone: active.timezone }).format(new Date())
  const overdue = active?.tasks.filter((task) => !task.completed_on && task.latest_date && task.latest_date < today) ?? []
  const waiting = care?.decisions.filter((item) => item.work_recorded && !item.feedback).length ?? 0
  const pendingAdvisor = advisorOverview?.advisories?.filter((a) => a.work_recorded?.status === 'performed' && !a.feedback) ?? []
  const photoConcern = care?.photo_checks[0]?.status === 'possible_problem'
  const rainAhead = currentWeather && weather.rain_probability >= 70
  const sprayWindow = currentWeather && weather.field_work_window?.status && weather.field_work_window.status !== 'unavailable'
    ? weather.field_work_window
    : null

  async function reportQuickOutcome(adviceId, helpfulness) {
    if (followupBusy) return
    setFollowupBusy(adviceId)
    setFollowupError('')
    setFollowupMessage('')
    try {
      const key = `home-${adviceId}-${helpfulness}-${Date.now()}`
      const res = await api.submitFieldFeedback(adviceId, { helpfulness, note: '' }, key)
      setFollowupMessage(res.learning_summary || 'Saved your follow-up so Field advisor can learn for next time.')
      const updated = await api.getFieldAdvisorOverview(id).catch(() => null)
      if (updated) setAdvisorOverview(updated)
    } catch (err) {
      setFollowupError(err.message)
    } finally {
      setFollowupBusy('')
    }
  }

  return (
    <div className="page-stack">
      <PageHeading title="My farm" description={field ? field.name + ' · ' + location(field) : 'Plan a crop and keep track of your season.'} />
      <section className="farm-hero">
        <div className="farm-hero-content">
          {active && <div className="hero-label"><Sprout size={17} aria-hidden="true" /> Growing this season</div>}
          <h2>{active ? active.crop_name : checkingCrop ? 'Checking your field…' : field ? 'What will you grow?' : 'Start with your field'}</h2>
          <p>{active ? 'See your tasks or make a note about what you noticed or did.'
            : checkingCrop ? 'Looking for your saved planting.'
              : cultivation?.error ? 'Open My crop to try loading your saved planting again.'
                : field ? 'See which crops may suit your district this season.'
                  : 'Tell us where you grow crops so we can use information for your area.'}</p>
          <button className="btn btn-hero" type="button" disabled={!!checkingCrop} onClick={() => navigate(nextPage)}>
            {checkingCrop ? 'Checking planting…' : active || cultivation?.error ? 'Open my crop' : field ? 'Find a crop' : 'Add a field'} <ArrowRight size={18} />
          </button>
          {field && cultivation && !active && !cultivation.error && (
            <button className="text-button hero-link" type="button" onClick={() => navigate('cultivation')}>I’ve already planted <ArrowRight size={16} /></button>
          )}
        </div>
      </section>
      {!field && <section className="panel first-season">
        <h2>How to get started</h2>
        <ol>
          <li><strong>Add a field</strong><span>Choose your state and district, and enter the size of your field.</span></li>
          <li><strong>Decide what to grow</strong><span>Compare crops or enter one you’ve already planted.</span></li>
          <li><strong>Keep track as it grows</strong><span>Use My crop to see tasks and save notes, from planting to harvest.</span></li>
        </ol>
      </section>}
      {(overdue.length > 0 || waiting > 0 || pendingAdvisor.length > 0 || photoConcern || rainAhead || followupMessage) && <section className="panel form-stack">
        <PanelTitle icon={CalendarDays} title="Things to check" />
        {followupError && <p className="notice notice-error" role="alert">{followupError}</p>}
        {followupMessage && <p className="notice notice-success" role="status"><Check size={16} /> {followupMessage}</p>}
        <ul className="plant-findings">
          {overdue.length > 0 && <li>{overdue.length} unfinished {overdue.length === 1 ? 'task is' : 'tasks are'} past the planned date.</li>}
          {waiting > 0 && <li>{waiting === 1 ? 'One completed step is' : waiting + ' completed steps are'} waiting for a follow-up.</li>}
          {pendingAdvisor.length > 0 && <li>{pendingAdvisor.length === 1 ? 'One Field advisor step is' : pendingAdvisor.length + ' Field advisor steps are'} waiting for how it worked.</li>}
          {photoConcern && <li>Your latest photo check flagged possible signs of a problem.</li>}
          {rainAhead && <li>The forecast shows up to a {weather.rain_probability}% chance of rain in the next {weather.rain_probability_window_hours} hours. Check the forecast before planned field work.</li>}
        </ul>
        {pendingAdvisor.slice(0, 2).map((item) => (
          <div className="notice" key={item.id}>
            <p>
              <strong>Quick follow-up ({item.focus_label}):</strong> {item.recommended_step?.title || 'Field step'}
            </p>
            <div className="form-actions">
              <button className="btn btn-secondary" type="button" disabled={!!followupBusy} onClick={() => reportQuickOutcome(item.id, 'helped')}>
                Yes, helped
              </button>
              <button className="btn btn-secondary" type="button" disabled={!!followupBusy} onClick={() => reportQuickOutcome(item.id, 'partly')}>
                Partly helped
              </button>
              <button className="btn btn-secondary" type="button" disabled={!!followupBusy} onClick={() => reportQuickOutcome(item.id, 'did_not_help')}>
                Didn’t help
              </button>
            </div>
          </div>
        ))}
        {(photoConcern || waiting > 0 || pendingAdvisor.length > 0 || (active && overdue.length > 0)) && <div className="form-actions">
          {(photoConcern || waiting > 0 || pendingAdvisor.length > 0) && <button className="text-button" type="button" onClick={() => navigate('advisor')}>
            Open Field advisor <ArrowRight size={16} />
          </button>}
          {active && (photoConcern || waiting > 0) && <button className="text-button" type="button" onClick={() => navigate('cultivation', 'care')}>
            Open quick crop check <ArrowRight size={16} />
          </button>}
          {active && overdue.length > 0 && <button className="text-button" type="button" onClick={() => navigate('cultivation', 'tasks')}>
            Open crop tasks <ArrowRight size={16} />
          </button>}
        </div>}
      </section>}
      {field && <div className="overview-grid">
        <section className="panel overview-panel">
          <PanelTitle icon={CalendarDays} title="My crop" status={active ? 'Growing' : undefined} />
          {!cultivation && <p role="status" className="muted">Loading your planting…</p>}
          {cultivation?.error && <p role="alert" className="muted">{cultivation.error}</p>}
          {cultivation && !cultivation.error && !active && <p className="muted">Your plan and field diary will appear here after you save a planting.</p>}
          {active && (
            <div className="overview-season">
              <p><strong>{active.crop_name}</strong><span> · Started {formatDate(active.start_date)}</span></p>
              {!!taskCount && <><progress value={completed} max={taskCount} aria-label="Cultivation tasks completed" /><small>{completed} of {taskCount} tasks completed</small></>}
              {latest && <small>Last diary entry {formatDate(latest.happened_on)}</small>}
            </div>
          )}
          {active && <div className="form-actions">
            <button className="text-button" type="button" onClick={() => navigate('cultivation')}>
              View tasks and notes <ArrowRight size={16} />
            </button>
            <button className="text-button" type="button" onClick={() => navigate('advisor')}>
              Ask Field advisor <ArrowRight size={16} />
            </button>
          </div>}
        </section>
        <section className="panel overview-panel">
          <PanelTitle icon={CloudSun} title="Field weather" status={currentWeather ? weather.provider_status === 'live' ? 'Just checked' : 'Last checked' : undefined} />
          {!hasCoordinates && <p className="muted">A field forecast needs the exact field location. You can share it when adding a field.</p>}
          {hasCoordinates && !weather && <p role="status" className="muted">Checking your field’s weather…</p>}
          {weather && !currentWeather && <p className="muted">{weather.provider_status === 'stale' ? 'The last forecast is out of date. Try checking again.' : 'Weather is unavailable right now. Try checking again in a moment.'}</p>}
          {currentWeather && (
            <>
              <div className="weather-metrics">
                <div><strong>{weather.temperature == null ? '—' : amount.format(weather.temperature) + '°'}</strong><small>Temperature</small></div>
                <div><strong>{weather.rain_probability == null ? '—' : weather.rain_probability + '%'}</strong><small>Highest rain chance in the next {weather.rain_probability_window_hours} hours</small></div>
                <div><strong>{weather.wind_speed == null ? '—' : amount.format(weather.wind_speed)} <Wind size={14} /></strong><small>Wind · km/h</small></div>
              </div>
              {sprayWindow && (
                <div className={`notice ${sprayWindow.status === 'good' ? 'notice-success' : 'notice-caution'}`}>
                  <p>
                    <strong>{sprayWindow.headline}</strong>
                    {sprayWindow.best_start && sprayWindow.best_end && (
                      <> · {formatWindowSpan(sprayWindow.best_start, sprayWindow.best_end)}</>
                    )}
                  </p>
                  <p className="muted">{sprayWindow.summary}</p>
                </div>
              )}
              <small className="muted">{weather.source} · {new Date(weather.observed_at).toLocaleString('en-IN', { dateStyle: 'medium', timeStyle: 'short' })}</small>
            </>
          )}
          {(hasCoordinates || cultivation?.error) && <button className="text-button" type="button" onClick={() => {
            if (hasCoordinates) setWeather(null)
            if (cultivation?.error) setCultivation(null)
            setRetry((value) => value + 1)
          }}>{hasCoordinates ? 'Check weather again' : 'Try loading My crop again'} <ArrowDownRight size={16} /></button>}
        </section>
      </div>}
      {fields.length > 0 && <section className="panel field-summary">
        <PanelTitle icon={MapPin} title="Your fields" />
        {fields.slice(0, 3).map((item) => (
          <div className="field-summary-row" key={item.field_id}>
            <div><strong>{item.name}</strong><small>{location(item)}</small></div>
            <span>{area(item)}</span>
          </div>
        ))}
        <button className="text-button" type="button" onClick={() => navigate('fields')}>Manage fields <ArrowRight size={16} /></button>
      </section>}
    </div>
  )
}

const emptyField = {
  name: '', field_name: '', state_name: '', district_name: '', size: '', unit: 'acres', latitude: '', longitude: '',
}

function FieldForm({ onSave }) {
  const [form, setForm] = useState(emptyField)
  const [locationData, setLocationData] = useState({ states: [], districts: [], forState: null })
  const [locationError, setLocationError] = useState('')
  const [locationRetry, setLocationRetry] = useState(0)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [locating, setLocating] = useState(false)
  const saving = useRef(false)
  const state = form.state_name

  useEffect(() => {
    let current = true
    api.getLocations(state).then((result) => {
      if (current) {
        setLocationData({ ...result, forState: state })
        setLocationError('')
      }
    }).catch((err) => {
      if (current) setLocationError(err.message)
    })
    return () => { current = false }
  }, [state, locationRetry])

  function update(event) {
    const { name, value } = event.target
    setForm((previous) => ({ ...previous, [name]: value, ...(name === 'state_name' && { district_name: '' }) }))
    if (name === 'state_name') setLocationError('')
  }

  function useLocation() {
    if (!navigator.geolocation) {
      setError('This device cannot share your location. You can save the field and skip its weather forecast.')
      return
    }
    setError('')
    setLocating(true)
    navigator.geolocation.getCurrentPosition(({ coords }) => {
      setForm((previous) => ({
        ...previous, latitude: coords.latitude.toFixed(6), longitude: coords.longitude.toFixed(6),
      }))
      setLocating(false)
    }, () => {
      setError('We couldn’t get your location. You can still save your field.')
      setLocating(false)
    }, { timeout: 8000 })
  }

  async function submit(event) {
    event.preventDefault()
    if (saving.current) return
    const { size, unit, latitude, longitude, ...details } = form
    if (!details.state_name || !details.district_name) {
      setError('Choose your state and district before saving the field.')
      return
    }
    if (Boolean(latitude) !== Boolean(longitude)) {
      setError('Enter both latitude and longitude, or leave both blank.')
      return
    }
    const fieldName = details.field_name.trim()
    const farmName = details.name.trim() || fieldName
    if (fieldName.length < 2 || farmName.length < 2) {
      setError('Use at least two letters or numbers for the field name and any farm name you enter.')
      return
    }
    const payload = {
      ...details, name: farmName, field_name: fieldName,
      area_hectares: unit === 'acres' ? Number(size) * HECTARES_PER_ACRE : Number(size),
      budget: null, season: null, soil_type: null, water_source: null,
      latitude: latitude === '' ? null : Number(latitude), longitude: longitude === '' ? null : Number(longitude),
    }
    saving.current = true
    setBusy(true)
    setError('')
    try {
      onSave(await api.createFarm(payload), payload)
      setForm(emptyField)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
      saving.current = false
    }
  }

  const districtLoading = state && locationData.forState !== state
  return (
    <form className="panel form-stack field-form" onSubmit={submit}>
      <PanelTitle icon={Plus} title="Add a field" />
      <label>What do you call this field?<input name="field_name" required minLength={2} maxLength={100} onChange={update} value={form.field_name} placeholder="e.g. North field" /></label>
      <div className="form-grid">
        <label>State
          <select name="state_name" required value={state} onChange={update} disabled={!locationData.states.length}>
            <option value="">{locationData.states.length ? 'Select a state' : locationError ? 'States unavailable' : 'Loading states…'}</option>
            {locationData.states.map((item) => <option key={item}>{item}</option>)}
          </select>
        </label>
        <label>District
          <select name="district_name" required value={form.district_name} onChange={update} disabled={!state || districtLoading || !locationData.districts.length}>
            <option value="">{!state ? 'Select a state first' : districtLoading ? 'Loading districts…' : locationData.districts.length ? 'Select a district' : 'Districts unavailable'}</option>
            {locationData.forState === state && locationData.districts.map((item) => <option key={item}>{item}</option>)}
          </select>
        </label>
        <label>How big is the field?<input name="size" type="number" min="0.0001" step="any" required onChange={update} value={form.size} placeholder="e.g. 2" /></label>
        <label>Unit<select name="unit" value={form.unit} onChange={update}><option value="acres">Acres</option><option value="hectares">Hectares</option></select></label>
      </div>
      {locationError && <div className="notice notice-error" role="alert"><p>{locationError}</p><button className="text-button" type="button" onClick={() => {
        setLocationError('')
        setLocationRetry((value) => value + 1)
      }}>Reload locations</button></div>}
      <details className="field-coordinates">
        <summary>Farm name and weather location <span className="optional">· Optional</span></summary>
        <label>Farm name<input name="name" maxLength={100} onChange={update} value={form.name} placeholder="e.g. Green Valley Farm" /></label>
        <p className="field-help">If you’re at this field, use your device location to get a forecast for it.</p>
        <button className="text-button" type="button" disabled={locating || busy} onClick={useLocation}><LocateFixed size={16} /> {locating ? 'Finding location…' : 'Use my current location'}</button>
        {form.latitude && form.longitude && <p className="field-help" role="status">Location added. Save the field to keep it.</p>}
        <div className="form-grid" onInvalid={(event) => { event.currentTarget.closest('details').open = true }}>
          <label>Latitude<input name="latitude" type="number" step="any" min="-90" max="90" onChange={update} value={form.latitude} /></label>
          <label>Longitude<input name="longitude" type="number" step="any" min="-180" max="180" onChange={update} value={form.longitude} /></label>
        </div>
      </details>
      {error && <p className="notice notice-error" role="alert">{error}</p>}
      <div className="form-actions"><button className="btn btn-primary" type="submit" disabled={busy || locating}>
        {busy ? 'Saving field…' : 'Save field'} <ArrowRight size={18} />
      </button></div>
    </form>
  )
}

function SoilTestPanel({ field }) {
  const farmId = field?.farm?.farm_id
  const [tests, setTests] = useState([])
  const [loading, setLoading] = useState(false)
  const [ph, setPh] = useState('')
  const [nitrogen, setNitrogen] = useState('')
  const [phosphorus, setPhosphorus] = useState('')
  const [potassium, setPotassium] = useState('')
  const [source, setSource] = useState('Soil Health Card')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [savedNotice, setSavedNotice] = useState('')

  useEffect(() => {
    if (!farmId) {
      setTests([])
      return
    }
    let current = true
    setLoading(true)
    api.listSoilTests(farmId).then((rows) => {
      if (current) setTests(Array.isArray(rows) ? rows : [])
    }).catch(() => {
      if (current) setTests([])
    }).finally(() => {
      if (current) setLoading(false)
    })
    return () => { current = false }
  }, [farmId])

  if (!farmId) return null

  const latest = tests[0]

  async function submitSoil(event) {
    event.preventDefault()
    if (busy) return
    if (ph === '' && nitrogen === '' && phosphorus === '' && potassium === '') {
      setError('Enter at least one soil reading (pH or Nitrogen, Phosphorus, Potassium).')
      return
    }
    setBusy(true)
    setError('')
    setSavedNotice('')
    try {
      const created = await api.createSoilTest({
        farm_id: farmId,
        ph: ph === '' ? null : Number(ph),
        nitrogen: nitrogen === '' ? null : Number(nitrogen),
        phosphorus: phosphorus === '' ? null : Number(phosphorus),
        potassium: potassium === '' ? null : Number(potassium),
        source: source.trim() || 'Farmer input',
      })
      setTests((prev) => [{ ...created, created_at: new Date().toISOString() }, ...prev])
      setPh('')
      setNitrogen('')
      setPhosphorus('')
      setPotassium('')
      setSavedNotice('Soil test saved. Field advisor will use these values automatically.')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel form-stack">
      <PanelTitle icon={Sprout} title="Plot soil test" status={latest ? 'Saved' : undefined} />
      <p className="muted">Save your Soil Health Card or lab test values for <strong>{field.farm.name}</strong> so Field advisor uses your real soil readings instead of regional averages.</p>
      {loading && <p className="muted" role="status">Loading saved soil tests…</p>}
      {latest && (
        <div className="notice">
          <p>
            <strong>Latest reading ({latest.source || 'Lab test'}):</strong>{' '}
            {latest.ph != null ? `pH ${latest.ph}` : 'pH —'} ·{' '}
            {latest.nitrogen != null ? `N ${latest.nitrogen} kg/ha` : 'N —'} ·{' '}
            {latest.phosphorus != null ? `P ${latest.phosphorus} kg/ha` : 'P —'} ·{' '}
            {latest.potassium != null ? `K ${latest.potassium} kg/ha` : 'K —'}
          </p>
        </div>
      )}
      <form className="form-stack" onSubmit={submitSoil}>
        <div className="form-grid">
          <label>Soil pH (0–14)
            <input type="number" step="0.1" min="0" max="14" placeholder="e.g. 6.8" value={ph} onChange={(e) => setPh(e.target.value)} disabled={busy} />
          </label>
          <label>Nitrogen (kg/ha)
            <input type="number" step="0.1" min="0" placeholder="e.g. 290" value={nitrogen} onChange={(e) => setNitrogen(e.target.value)} disabled={busy} />
          </label>
          <label>Phosphorus (kg/ha)
            <input type="number" step="0.1" min="0" placeholder="e.g. 18" value={phosphorus} onChange={(e) => setPhosphorus(e.target.value)} disabled={busy} />
          </label>
          <label>Potassium (kg/ha)
            <input type="number" step="0.1" min="0" placeholder="e.g. 165" value={potassium} onChange={(e) => setPotassium(e.target.value)} disabled={busy} />
          </label>
        </div>
        <label>Test source <span className="optional">· Optional</span>
          <input type="text" maxLength={100} value={source} onChange={(e) => setSource(e.target.value)} placeholder="e.g. Soil Health Card" disabled={busy} />
        </label>
        {error && <p className="notice notice-error" role="alert">{error}</p>}
        {savedNotice && <p className="notice notice-success" role="status"><Check size={16} /> {savedNotice}</p>}
        <div className="form-actions">
          <button className="btn btn-secondary" type="submit" disabled={busy}>
            {busy ? 'Saving soil test…' : 'Save soil test'}
          </button>
        </div>
      </form>
    </section>
  )
}

export function FarmFields({ fields, field, onSelect, onSave }) {
  return (
    <div className="page-stack">
      <PageHeading title="My fields" description={fields.length ? 'Choose a field to work on it, or add another one.' : 'Add the field where you grow or plan to grow a crop.'} />
      <div className="fields-layout">
        <FieldForm onSave={onSave} />
        {fields.length > 0 && <section className="panel saved-fields">
          <PanelTitle icon={MapPin} title="Saved fields" />
          {fields.map((item) => (
            <button key={item.field_id} className="field-row" type="button" aria-current={field?.field_id === item.field_id ? 'true' : undefined} onClick={() => onSelect(item.field_id)}>
              <span><strong>{item.name}</strong><small>{item.farm.name !== item.name && item.farm.name + ' · '}{location(item)}</small><small>{area(item)}</small></span>
              {field?.field_id === item.field_id ? <Check size={18} aria-label="Selected" /> : <ChevronRight size={17} aria-hidden="true" />}
            </button>
          ))}
        </section>}
      </div>
      {field && <SoilTestPanel field={field} />}
    </div>
  )
}

export function CropFinder({ field, screening, onSetup, onChoose, onPlanting, onScreen }) {
  const defaultAreaAcres = field?.area_hectares ? Number((field.area_hectares / 0.40468564224).toFixed(2)) : 2.0
  const [stateName, setStateName] = useState(screening?.stateName ?? field?.farm.state_name ?? '')
  const [districtName, setDistrictName] = useState(screening?.districtName ?? field?.farm.district_name ?? '')
  const [budget, setBudget] = useState(screening?.budget ?? '')
  const [areaAcres, setAreaAcres] = useState(screening?.areaAcres ?? String(defaultAreaAcres))
  const [savedSoil, setSavedSoil] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const result = screening?.result
  const canScreen = (stateName.trim() && districtName.trim()) || (field?.farm.state_name && field?.farm.district_name)
  const farmId = field?.farm?.farm_id

  useEffect(() => {
    if (field?.farm?.state_name) setStateName(field.farm.state_name)
    if (field?.farm?.district_name) setDistrictName(field.farm.district_name)
    if (field?.area_hectares) setAreaAcres(String(Number((field.area_hectares / 0.40468564224).toFixed(2))))
  }, [field?.field_id, field?.farm?.state_name, field?.farm?.district_name, field?.area_hectares])

  useEffect(() => {
    if (!farmId) {
      setSavedSoil(null)
      return
    }
    let current = true
    api.listSoilTests(farmId).then((rows) => {
      if (!current) return
      setSavedSoil(Array.isArray(rows) && rows.length > 0 ? rows[0] : null)
    }).catch(() => {
      if (current) setSavedSoil(null)
    })
    return () => { current = false }
  }, [farmId])

  async function submit(event) {
    event.preventDefault()
    if (busy || !canScreen) return
    setBusy(true)
    setError('')
    try {
      const budgetVal = budget === '' ? null : Number(budget)
      const areaVal = Number(areaAcres) > 0 ? Number(areaAcres) : defaultAreaAcres
      const response = await api.recommendIntelligentCrops({
        state_name: stateName.trim(),
        district_name: districtName.trim(),
        budget: budgetVal,
        area_acres: areaVal,
        field_id: field?.field_id ?? null,
      })
      onScreen({ result: response, stateName, districtName, budget, areaAcres })
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const pathway = result?.patent_framework?.advisory_pathway
  const insufficient = result?.status === 'insufficient_evidence' || pathway === 'defer'
  const limited = result?.recommendations?.length > 0 && result.recommendations.every((crop) => crop.confidence === 'Limited')
  const decisionBatchId = result?.patent_framework?.decision_batch_id ?? null

  return (
    <div className="page-stack">
      <PageHeading title="Find a crop" description="Enter your district, budget, and land area. AgroNexus automatically checks the current season, local climate, soil records, and crop history." />
      {!field ? (
        <section className="panel form-stack">
          <PanelTitle title="Add your field first" icon={MapPin} />
          <p className="muted">Tell us the state and district of your field so we can check soil, climate, and crop history for your area.</p>
          <div><button className="btn btn-primary" type="button" onClick={onSetup}>Add a field <ArrowRight size={17} /></button></div>
        </section>
      ) : (
        <form className="panel form-stack" onSubmit={submit}>
          <div><h2>{field.name}</h2><p>{location(field)} · {area(field)}</p></div>
          <div className="form-grid">
            <label>State
              <input value={stateName} required maxLength={120} onChange={(e) => setStateName(e.target.value)} disabled={busy} />
            </label>
            <label>District
              <input value={districtName} required maxLength={120} onChange={(e) => setDistrictName(e.target.value)} disabled={busy} />
            </label>
            <label>Land area (acres)
              <input type="number" step="0.01" min="0.05" required value={areaAcres} onChange={(e) => setAreaAcres(e.target.value)} disabled={busy} />
            </label>
            <label>Planned budget (₹)
              <input type="number" step="100" min="0" placeholder="Optional / unknown" value={budget} onChange={(e) => setBudget(e.target.value)} disabled={busy} />
            </label>
          </div>
          <p className="muted">
            Season, regional rainfall &amp; temperature, and 12-nutrient Soil Health Card context are gathered automatically.{' '}
            {savedSoil ? `Using your saved plot soil test (pH ${savedSoil.ph ?? '—'}).` : 'Add an optional lab soil test under My fields for finer plot matching.'}
          </p>
          <div className="form-actions">
            <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Checking local evidence & crops…' : 'Find suitable crops'} <ArrowRight size={17} /></button>
          </div>
        </form>
      )}
      {field && <button className="text-button" type="button" onClick={onPlanting}>I’ve already planted <ArrowRight size={16} /></button>}
      {error && <p className="notice notice-error" role="alert">{error}</p>}
      {busy && <p className="sr-only" role="status">Analyzing crops for your district and season…</p>}
      {result && <section className="page-stack crop-results" aria-label="Crop recommendation results">
        <div className="section-heading">
          <h2>{insufficient ? 'District data unavailable' : 'Recommended crops'}</h2>
          <div className="hero-actions">
            <span className="status-tag">{result.location.season} season (auto)</span>
            {pathway && <span className="status-tag">{pathway === 'enhanced' ? 'Enhanced evidence check' : pathway === 'basic' ? 'Basic climate & rules check' : 'Needs more local details'}</span>}
          </div>
        </div>
        {result.feasibility?.reason && <p className="notice" role="status">{result.feasibility.reason}</p>}
        {insufficient ? (
          <p className="notice notice-caution" role="status">Mandatory climate or district records could not be verified for {result.location.district}. You can still record a crop you already grow in My crop.</p>
        ) : limited ? (
          <p className="notice notice-caution" role="status">We have limited local records for this district. Review soil and rainfall assumptions carefully or consult a local agricultural adviser.</p>
        ) : (
          <p className="muted">Rankings combine suitability, climate fit, and past harvest evidence (not guaranteed yield). Open any crop to inspect checks and missing details.</p>
        )}
        <div className="crop-results-grid">
          {result.recommendations.map((crop) => (
            <article className="panel crop-card" key={crop.crop_id}>
              <div className="crop-card-top">
                <span className="panel-icon"><Sprout size={23} /></span>
                {crop.rank && <span className="crop-rank">Rank {crop.rank} · {amount.format(crop.final_score)}/100</span>}
              </div>
              <h3>{formatCropName(crop.crop)}</h3>
              <small className="muted">
                {crop.confidence} evidence ({crop.confidence_score}/100)
                {crop.expected_outcome_index != null ? ` · Relative productivity index: ${crop.expected_outcome_index}/100 (crop baseline 50, not t/ha)` : ''}
                {crop.v3_physical_yield?.point_estimate != null ? ` · Est. yield: ${crop.v3_physical_yield.point_estimate} ${crop.v3_physical_yield.unit}` : ''}
                {crop.v3_physical_yield?.expected_production_for_area != null ? ` · Est. output: ${crop.v3_physical_yield.expected_production_for_area} ${crop.v3_physical_yield.expected_production_unit || 'tonnes'}` : ''}
                {!crop.eligible ? ' · Caution: outside key tolerance' : ''}
              </small>
              <p>{crop.explanation.strengths[0] || crop.explanation.climate}</p>
              <details>
                <summary>Why this crop matches, yield, market &amp; risks</summary>
                <ul>
                  <li><strong>Soil:</strong> {crop.explanation.soil}</li>
                  <li><strong>Climate:</strong> {crop.explanation.climate}</li>
                  <li><strong>History:</strong> {crop.explanation.historical_performance}</li>
                  <li><strong>Water &amp; irrigation:</strong> {crop.explanation.water_irrigation}</li>
                  <li><strong>Duration:</strong> {crop.explanation.duration}</li>
                  {crop.v3_physical_yield && (
                    <li>
                      <strong>Physical yield ({crop.v3_physical_yield.pathway}):</strong>{' '}
                      {crop.v3_physical_yield.point_estimate != null
                        ? `${crop.v3_physical_yield.point_estimate} ${crop.v3_physical_yield.unit}` +
                          (crop.v3_physical_yield.interval_90 ? ` (90% interval: ${crop.v3_physical_yield.interval_90[0]}–${crop.v3_physical_yield.interval_90[1]})` : '')
                        : 'Statistical reference only / unavailable'}
                    </li>
                  )}
                  {crop.v3_market_context && (
                    <li>
                      <strong>Market reference:</strong>{' '}
                      {crop.v3_market_context.latest_mandi_median_inr_qtl != null
                        ? `Mandi median ₹${crop.v3_market_context.latest_mandi_median_inr_qtl}/qtl`
                        : crop.v3_market_context.latest_farm_harvest_inr_qtl != null
                          ? `Farm harvest ₹${crop.v3_market_context.latest_farm_harvest_inr_qtl}/qtl`
                          : 'Current market price unavailable'}
                    </li>
                  )}
                  {crop.v3_financial_feasibility && (
                    <li>
                      <strong>Financial feasibility:</strong>{' '}
                      Unverified for 2026 ({crop.v3_financial_feasibility.restriction})
                    </li>
                  )}
                  {crop.v3_risk_intelligence && (
                    <li>
                      <strong>Risk profile ({crop.v3_risk_intelligence.composite_severity}):</strong>{' '}
                      Climate {crop.v3_risk_intelligence.components?.climate_risk?.severity ?? 'unknown'}, Water {crop.v3_risk_intelligence.components?.water_risk?.severity ?? 'unknown'}, Production {crop.v3_risk_intelligence.components?.production_risk?.severity ?? 'unknown'}, Economic {crop.v3_risk_intelligence.components?.economic_risk?.severity ?? 'unknown'}
                    </li>
                  )}
                  {crop.v3_lifecycle?.classification && crop.v3_lifecycle.classification !== 'annual_or_biennial' && (
                    <li>
                      <strong>Lifecycle:</strong> {crop.v3_lifecycle.classification} (establishment {crop.v3_lifecycle.establishment_period_years} yrs; first harvest {crop.v3_lifecycle.first_commercial_harvest})
                    </li>
                  )}
                  {crop.v3_water_assessment && (
                    <li>
                      <strong>Pre-planting water assessment:</strong>{' '}
                      {crop.v3_water_assessment.supported_fao56_kc
                        ? `FAO-56 Kc (mid): ${crop.v3_water_assessment.kc_mid}`
                        : 'FAO-56 Kc unavailable'}
                      {crop.v3_water_assessment.total_duration_days ? ` · Duration ~${crop.v3_water_assessment.total_duration_days} days` : ''}
                      {crop.v3_water_assessment.groundwater_extraction_pct != null ? ` · District groundwater: ${crop.v3_water_assessment.groundwater_category} (${crop.v3_water_assessment.groundwater_extraction_pct}%)` : ''}
                      {' · Plot irrigation: unknown'}
                    </li>
                  )}
                  {crop.v3_nutrient_considerations?.crop_ph_range && (
                    <li>
                      <strong>Soil pH preference:</strong>{' '}
                      {crop.v3_nutrient_considerations.crop_ph_range[0]}–{crop.v3_nutrient_considerations.crop_ph_range[1]}
                      {crop.v3_nutrient_considerations.salinity_ece_threshold_ds_m != null ? ` · Salinity threshold: ${crop.v3_nutrient_considerations.salinity_ece_threshold_ds_m} dS/m` : ''}
                    </li>
                  )}
                  {crop.explanation.risk_factors.length > 0 && <li><strong>Risks:</strong> {crop.explanation.risk_factors.join(' ')}</li>}
                  {crop.explanation.limitations.length > 0 && <li><strong>Notes:</strong> {crop.explanation.limitations.join(' ')}</li>}
                </ul>
              </details>
              <button className="btn btn-secondary" type="button" onClick={() => onChoose(crop.crop, decisionBatchId)}>Choose {formatCropName(crop.crop)} <ArrowRight size={16} /></button>
            </article>
          ))}
        </div>
        <details className="panel evidence-details">
          <summary>How we compared crops &amp; soil context</summary>
          <p>{result.methodology}</p>
          {result.climate_summary?.seasonal_tmean_c != null && (
            <p>
              District climate baseline ({result.climate_summary.coverage_years} years): mean temperature{' '}
              <strong>{result.climate_summary.seasonal_tmean_c}°C</strong>, rain{' '}
              <strong>{result.climate_summary.seasonal_rainfall_mm} mm</strong> ({result.climate_summary.rain_scope}).
            </p>
          )}
          <p>{result.soil_profile.district_shc?.note || 'No regional Soil Health Card distribution found for this district.'}</p>
        </details>
      </section>}
    </div>
  )
}
