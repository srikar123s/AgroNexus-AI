import { useEffect, useRef, useState } from 'react'
import {
  ArrowDownRight, ArrowRight, ArrowUpRight, BookOpen, CalendarDays, Check,
  ChevronRight, CloudSun, FlaskConical, LocateFixed, MapPin, Plus, Sprout, Wind,
} from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'

const HECTARES_PER_ACRE = 0.40468564224
const amount = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 })

function area(field) {
  return field.area_hectares == null ? 'Area unavailable' : amount.format(field.area_hectares / HECTARES_PER_ACRE) + ' acres'
}

function location(field) {
  return [field.farm.district_name, field.farm.state_name].filter(Boolean).join(', ') || 'Location unavailable'
}

export function PageHeading({ title, description, action }) {
  return (
    <div className="page-heading">
      <div><h1>{title}</h1>{description && <p>{description}</p>}</div>
      {action}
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
  const [retry, setRetry] = useState(0)
  const id = field?.field_id
  const latitude = field?.latitude ?? field?.farm.latitude
  const longitude = field?.longitude ?? field?.farm.longitude
  const hasCoordinates = Number.isFinite(latitude) && Number.isFinite(longitude)

  useEffect(() => {
    if (!id) return
    let current = true
    api.getActiveCultivation(id).then(({ cultivation: active }) => {
      if (current) setCultivation({ active })
    }).catch((err) => {
      if (current) setCultivation({ error: err.message })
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

  return (
    <div className="page-stack">
      <PageHeading title="Farm overview" description={field ? location(field) : 'Plan the season, from crop choice to harvest.'}
        action={field && <button className="btn btn-secondary" type="button" onClick={() => navigate('fields')}><MapPin size={17} /> My fields</button>} />
      <section className="farm-hero">
        <div className="farm-hero-content">
          <div className="hero-label"><Sprout size={17} /> {active ? 'Active season' : field ? field.name : 'Getting started'}</div>
          <h2>{active ? active.crop_name : field ? 'Plan your next crop.' : 'Start with your field.'}</h2>
          <p>{active ? 'Check your plan, record field work, and keep track of this season.'
            : field ? 'Compare crops using the season and evidence available for your district.'
              : 'Add a field to see suitable crops and keep a record of your season.'}</p>
          <button className="btn btn-hero" type="button" onClick={() => navigate(active ? 'cultivation' : field ? 'crops' : 'fields')}>
            {active ? 'Open cultivation' : field ? 'Find crops' : 'Add a field'} <ArrowRight size={18} />
          </button>
        </div>
      </section>
      <div className="overview-grid">
        <section className="panel overview-panel">
          <PanelTitle icon={CalendarDays} title="Cultivation" status={active ? 'Active' : undefined} />
          {!field && <p className="muted">Save a field to start a cultivation.</p>}
          {field && !cultivation && <p role="status" className="muted">Checking this field’s cultivation…</p>}
          {cultivation?.error && <p role="alert" className="muted">{cultivation.error}</p>}
          {cultivation && !cultivation.error && !active && <p className="muted">No active cultivation for this field. If you’ve already planted, you can record it here.</p>}
          {active && (
            <div className="overview-season">
              <p><strong>{active.crop_name}</strong><span> · Started {formatDate(active.start_date)}</span></p>
              {!!taskCount && <><progress value={completed} max={taskCount} aria-label="Cultivation tasks completed" /><small>{completed} of {taskCount} tasks completed</small></>}
              {latest && <small>Last diary entry {formatDate(latest.happened_on)}</small>}
            </div>
          )}
          {field && <button className="text-button" type="button" onClick={() => navigate('cultivation')}>
            {active ? 'View plan and diary' : 'Open cultivation'} <ArrowRight size={16} />
          </button>}
        </section>
        <section className="panel overview-panel">
          <PanelTitle icon={CloudSun} title="Field weather" status={currentWeather ? weather.provider_status === 'live' ? 'Live' : 'Cached' : undefined} />
          {!field && <p className="muted">Weather uses the coordinates you provide when adding a field.</p>}
          {field && !hasCoordinates && <p className="muted">This field has no saved coordinates. A field forecast is unavailable.</p>}
          {hasCoordinates && !weather && <p role="status" className="muted">Checking the weather provider…</p>}
          {weather && !currentWeather && <p className="muted">{weather.provider_status === 'stale' ? 'The last forecast is out of date.' : 'The forecast provider is unavailable.'}</p>}
          {currentWeather && (
            <>
              <div className="weather-metrics">
                <div><strong>{weather.temperature == null ? '—' : amount.format(weather.temperature) + '°'}</strong><small>Temperature</small></div>
                <div><strong>{weather.rain_probability == null ? '—' : weather.rain_probability + '%'}</strong><small>Peak rain chance · {weather.rain_probability_window_hours}h</small></div>
                <div><strong>{weather.wind_speed == null ? '—' : amount.format(weather.wind_speed)} <Wind size={14} /></strong><small>Wind · km/h</small></div>
              </div>
              <small className="muted">{weather.source} · {new Date(weather.observed_at).toLocaleString('en-IN', { dateStyle: 'medium', timeStyle: 'short' })}</small>
            </>
          )}
          {(hasCoordinates || cultivation?.error) && <button className="text-button" type="button" onClick={() => {
            if (hasCoordinates) setWeather(null)
            if (cultivation?.error) setCultivation(null)
            setRetry((value) => value + 1)
          }}>Refresh conditions <ArrowDownRight size={16} /></button>}
        </section>
      </div>
      <section className="panel field-summary">
        <PanelTitle icon={MapPin} title="Your fields" />
        {fields.length ? fields.slice(0, 3).map((item) => (
          <div className="field-summary-row" key={item.field_id}>
            <div><strong>{item.name}</strong><small>{location(item)}</small></div>
            <span>{area(item)}</span>
          </div>
        )) : <p className="muted">Your saved fields will appear here.</p>}
        <button className="text-button" type="button" onClick={() => navigate('fields')}>{fields.length ? 'Manage fields' : 'Set up your first field'} <ArrowRight size={16} /></button>
      </section>
    </div>
  )
}

const emptyField = {
  name: '', field_name: '', state_name: '', district_name: '', area_acres: '', budget: '', latitude: '', longitude: '',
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
      setError('Location access is unavailable. Enter the coordinates manually.')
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
      setError('The browser couldn’t get your location. You can enter coordinates manually.')
      setLocating(false)
    }, { timeout: 8000 })
  }

  async function submit(event) {
    event.preventDefault()
    if (saving.current) return
    const { area_acres, budget, latitude, longitude, ...details } = form
    if (Boolean(latitude) !== Boolean(longitude)) {
      setError('Enter both latitude and longitude, or leave both blank.')
      return
    }
    if (details.name.trim().length < 2 || details.field_name.trim().length < 2) {
      setError('Enter at least two characters for the farm and field names.')
      return
    }
    const payload = {
      ...details, name: details.name.trim(), field_name: details.field_name.trim(),
      area_hectares: Number(area_acres) * HECTARES_PER_ACRE,
      budget: budget === '' ? null : Number(budget), season: null, soil_type: null, water_source: null,
      latitude: latitude === '' ? null : Number(latitude), longitude: longitude === '' ? null : Number(longitude),
    }
    saving.current = true
    setBusy(true)
    setError('')
    try {
      onSave(await api.createFarm(payload), payload, budget)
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
    <form className="panel form-stack" onSubmit={submit}>
      <PanelTitle icon={Plus} title="Add a field" />
      <div className="form-grid">
        <label>Farm name<input name="name" required minLength={2} maxLength={100} onChange={update} value={form.name} placeholder="e.g. Green Valley Farm" /></label>
        <label>Field name<input name="field_name" required minLength={2} maxLength={100} onChange={update} value={form.field_name} placeholder="e.g. North field" /></label>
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
        <label>Land area (acres)<input name="area_acres" type="number" min="0.0001" step="any" required onChange={update} value={form.area_acres} placeholder="e.g. 2" /></label>
        <label><span>Budget (₹) <span className="optional">(optional)</span></span><input name="budget" type="number" min="0" step="0.01" onChange={update} value={form.budget} placeholder="For crop screening" /></label>
      </div>
      {locationError && <div className="notice notice-error" role="alert"><p>{locationError}</p><button className="text-button" type="button" onClick={() => {
        setLocationError('')
        setLocationRetry((value) => value + 1)
      }}>Reload locations</button></div>}
      <details className="field-coordinates">
        <summary>Field coordinates <span className="optional">· Optional, for weather</span></summary>
        <div className="form-grid">
          <label>Latitude<input name="latitude" type="number" step="any" min="-90" max="90" onChange={update} value={form.latitude} /></label>
          <label>Longitude<input name="longitude" type="number" step="any" min="-180" max="180" onChange={update} value={form.longitude} /></label>
        </div>
        <button className="text-button" type="button" disabled={locating || busy} onClick={useLocation}><LocateFixed size={16} /> {locating ? 'Finding location…' : 'Use my current location'}</button>
      </details>
      {error && <p className="notice notice-error" role="alert">{error}</p>}
      <div className="form-actions"><button className="btn btn-primary" type="submit" disabled={busy || locating || !form.district_name}>
        {busy ? 'Saving field…' : 'Save and find crops'} <ArrowRight size={18} />
      </button></div>
    </form>
  )
}

export function FarmFields({ fields, field, onSelect, onSave }) {
  return (
    <div className="page-stack">
      <PageHeading title="My fields" description="Save the fields you want to plan and monitor." />
      <div className="fields-layout">
        <FieldForm onSave={onSave} />
        <section className="panel saved-fields">
          <PanelTitle icon={MapPin} title="Saved fields" />
          {!fields.length && <p className="muted">No fields saved yet.</p>}
          {fields.map((item) => (
            <button key={item.field_id} className="field-row" type="button" aria-pressed={field?.field_id === item.field_id} onClick={() => onSelect(item.field_id)}>
              <span><strong>{item.name}</strong><small>{item.farm.name} · {location(item)}</small><small>{area(item)}</small></span>
              {field?.field_id === item.field_id ? <Check size={18} aria-label="Selected" /> : <ChevronRight size={17} aria-hidden="true" />}
            </button>
          ))}
        </section>
      </div>
    </div>
  )
}

export function CropFinder({ field, initialBudget, screening, onSetup, onChoose, onScreen }) {
  const [budget, setBudget] = useState(screening?.budget ?? initialBudget ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const result = screening?.result
  const canScreen = field?.farm.state_name && field?.farm.district_name && field?.area_hectares > 0

  async function submit(event) {
    event.preventDefault()
    if (busy || !canScreen) return
    setBusy(true)
    setError('')
    try {
      const response = await api.recommendFarmerCrops({
        state_name: field.farm.state_name, district_name: field.farm.district_name,
        area_acres: field.area_hectares / HECTARES_PER_ACRE, budget: Number(budget),
      })
      onScreen({ result: response, budget })
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const insufficient = result?.status === 'insufficient_evidence'
  const limited = result?.recommendations.length > 0 && result.recommendations.every((crop) => crop.confidence === 'Limited')

  return (
    <div className="page-stack">
      <PageHeading title="Crop finder" description="Compare crops using the available evidence for your district and season." />
      {!canScreen ? (
        <section className="panel form-stack">
          <PanelTitle title="Field details needed" icon={MapPin} />
          <p className="muted">Choose a field with a saved state, district, and land area.</p>
          <div><button className="btn btn-primary" type="button" onClick={onSetup}>Go to my fields <ArrowRight size={17} /></button></div>
        </section>
      ) : (
        <form className="panel crop-search" onSubmit={submit}>
          <div><h2>{field.name}</h2><p>{location(field)} · {area(field)}</p></div>
          <label>Budget (₹)<input type="number" min="0" step="0.01" required value={budget} onChange={(event) => setBudget(event.target.value)} placeholder="Enter budget" /></label>
          <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Checking evidence…' : 'Find crops'} <ArrowRight size={17} /></button>
          <small>Budget is recorded for feasibility. The crop score uses agronomic evidence.</small>
        </form>
      )}
      {error && <p className="notice notice-error" role="alert">{error}</p>}
      {busy && <p className="sr-only" role="status">Checking crop evidence…</p>}
      {result && <section className="page-stack crop-results" aria-label="Crop screening results">
        <div className="section-heading"><h2>{insufficient ? 'Catalog references' : 'Crop shortlist'}</h2><span className="status-tag">{result.inputs.season} season</span></div>
        {insufficient ? <p className="notice" role="status">There is insufficient local evidence to rank crops for this district and season.</p>
          : limited ? <p className="notice notice-caution" role="status">All crops shown have limited evidence. Confirm local growing conditions before choosing what to plant.</p>
            : <p className="muted">Screening points reflect available evidence. Check each crop’s limitations before selecting it.</p>}
        <div className="crop-results-grid">
          {result.recommendations.map((crop) => {
            const tied = crop.suitability_score != null &&
              result.recommendations.some((other) => other.crop_id !== crop.crop_id && other.suitability_score === crop.suitability_score)
            return (
              <article className="panel crop-card" key={crop.crop_id}>
                <div className="crop-card-top">
                  <span className="panel-icon"><Sprout size={23} /></span>
                  {crop.rank && <span className="crop-rank">{tied ? 'Tied score' : 'Rank ' + crop.rank}</span>}
                </div>
                <h3>{crop.crop}</h3>
                {crop.suitability_score != null && (
                  <>
                    <div className="crop-score"><strong>{amount.format(crop.suitability_score)}</strong><span>screening points</span></div>
                    <div className="coverage">
                      <span>Evidence coverage · {crop.confidence}</span><strong>{Math.round(crop.score_coverage * 100)}%</strong>
                      <progress value={crop.score_coverage} max="1" aria-label="Evidence coverage" />
                    </div>
                  </>
                )}
                {crop.why_this_crop[0] && <p>{crop.why_this_crop[0]}</p>}
                <details>
                  <summary>Evidence and limitations</summary>
                  <ul>{[...crop.why_this_crop, ...crop.limitations].map((reason) => <li key={reason}>{reason}</li>)}</ul>
                  {crop.growth_duration_days?.every(Number.isFinite) && <p>Catalog duration {crop.growth_duration_days.join('–')} days.</p>}
                </details>
                <button className="btn btn-secondary" type="button" onClick={() => onChoose(crop.crop)}>Choose {crop.crop} <ArrowRight size={16} /></button>
              </article>
            )
          })}
        </div>
        <details className="panel evidence-details">
          <summary>About this screening</summary>
          <p>{result.methodology}</p>
          <p>Historical records for this district and season <strong>{amount.format(result.evidence.historical_rows)}</strong></p>
          <p>Comparable historical climate <strong>{result.evidence.climate_source === 'unavailable' ? 'Unavailable' : 'Available'}</strong></p>
          <p>{result.evidence.coverage_rules}</p>
          {result.feasibility.status === 'unavailable' && <p>Costs and returns are unavailable. Missing inputs include {result.feasibility.missing.join(', ')}.</p>}
        </details>
      </section>}
    </div>
  )
}

const researchLabels = {
  fixed_full_evidence: 'Fixed, full evidence',
  global_action_scoring: 'Global action scoring',
  context_only_adaptation: 'Context-only adaptation',
  agronexus_joint_adaptive: 'Joint adaptation',
}

export function Research() {
  const [cycles, setCycles] = useState('30')
  const [seed, setSeed] = useState('42')
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [sample, setSample] = useState(null)
  const [sampleBusy, setSampleBusy] = useState(false)
  const [sampleError, setSampleError] = useState('')

  async function run(event) {
    event.preventDefault()
    if (running) return
    setRunning(true)
    setError('')
    try {
      setResult(await api.runBenchmarks(Number(cycles), Number(seed)))
    } catch (err) {
      setError(err.message)
    } finally {
      setRunning(false)
    }
  }

  async function loadSample() {
    setSampleBusy(true)
    setSampleError('')
    try {
      setSample(await api.analyzeDiseaseImage({ crop: 'Tomato', crop_stage: 'flowering', sample_id: 'early_blight_high' }))
    } catch (err) {
      setSampleError(err.message)
    } finally {
      setSampleBusy(false)
    }
  }

  return (
    <div className="page-stack">
      <PageHeading title="Research lab" description="Explore the frozen V2 simulation and inspect a sample evidence record." />
      <div className="notice research-notice"><FlaskConical size={19} /><p>Research results are simulated. Field effectiveness and disease diagnosis require separate validation.</p></div>
      <section className="panel form-stack">
        <PanelTitle icon={FlaskConical} title="Adaptive benchmark" />
        <form className="research-form" onSubmit={run}>
          <label>Cycles<input type="number" min="10" max="100" step="1" required value={cycles} onChange={(event) => setCycles(event.target.value)} /></label>
          <label>Random seed<input type="number" min="0" max="4294967295" step="1" required value={seed} onChange={(event) => setSeed(event.target.value)} /></label>
          <button type="submit" className="btn btn-primary" disabled={running}>{running ? 'Running simulation…' : 'Run benchmark'} <ArrowUpRight size={17} /></button>
        </form>
        {error && <p className="notice notice-error" role="alert">{error}</p>}
        {result && <div className="benchmark-results" aria-live="polite">
          <p className="muted">{result.cycles} cycles · seed {result.seed}. The frozen comparator uses different evidence policies and starting conditions across arms.</p>
          <div className="table-scroll" tabIndex={0}>
            <table>
              <caption className="sr-only">Frozen V2 simulation results</caption>
              <thead><tr><th scope="col">Decision policy</th><th scope="col">Mean absolute deviation</th><th scope="col">Mean evidence items</th><th scope="col">Oracle action match</th></tr></thead>
              <tbody>{Object.entries(result.baselines).map(([key, row]) => (
                <tr key={key}><th scope="row">{researchLabels[key] ?? row.label}</th><td>{row.overall_mad}</td><td>{row.mean_attributes_fetched}</td><td>{row.optimal_action_rate_percent}%</td></tr>
              ))}</tbody>
            </table>
          </div>
        </div>}
      </section>
      <section className="panel form-stack">
        <PanelTitle icon={BookOpen} title="Sample disease evidence" />
        <p className="muted">Load a preset tomato example from the deterministic disease adapter.</p>
        <div><button className="btn btn-secondary" type="button" disabled={sampleBusy} onClick={loadSample}>{sampleBusy ? 'Loading sample…' : 'Load sample'}</button></div>
        {sampleError && <p className="notice notice-error" role="alert">{sampleError}</p>}
        {sample && <div className="notice" role="status"><div><strong>{sample.disease_name}</strong><p>{sample.summary}</p></div></div>}
      </section>
    </div>
  )
}
