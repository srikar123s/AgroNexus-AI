import { useEffect, useRef, useState } from 'react'
import {
  ArrowDownRight, ArrowRight, CalendarDays, Check,
  ChevronRight, CloudSun, LocateFixed, MapPin, Plus, Sprout, Wind,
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
  const photoConcern = care?.photo_checks[0]?.status === 'possible_problem'
  const rainAhead = currentWeather && weather.rain_probability >= 70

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
      {(overdue.length > 0 || waiting > 0 || photoConcern || rainAhead) && <section className="panel form-stack">
        <PanelTitle icon={CalendarDays} title="Things to check" />
        <ul className="plant-findings">
          {overdue.length > 0 && <li>{overdue.length} unfinished {overdue.length === 1 ? 'task is' : 'tasks are'} past the planned date.</li>}
          {waiting > 0 && <li>{waiting === 1 ? 'One completed step is' : waiting + ' completed steps are'} waiting for a follow-up.</li>}
          {photoConcern && <li>Your latest photo check flagged possible signs of a problem.</li>}
          {rainAhead && <li>The forecast shows up to a {weather.rain_probability}% chance of rain in the next {weather.rain_probability_window_hours} hours. Check the forecast before planned field work.</li>}
        </ul>
        {active && (photoConcern || waiting > 0 || overdue.length > 0) && <div className="form-actions">
          {(photoConcern || waiting > 0) && <button className="text-button" type="button" onClick={() => navigate('advisor')}>
            Open Field advisor <ArrowRight size={16} />
          </button>}
          {(photoConcern || waiting > 0) && <button className="text-button" type="button" onClick={() => navigate('cultivation', 'care')}>
            Open quick crop check <ArrowRight size={16} />
          </button>}
          {overdue.length > 0 && <button className="text-button" type="button" onClick={() => navigate('cultivation', 'tasks')}>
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
    </div>
  )
}

export function CropFinder({ field, screening, onSetup, onChoose, onPlanting, onScreen }) {
  const [budget, setBudget] = useState(screening?.budget ?? '')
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
        area_acres: field.area_hectares / HECTARES_PER_ACRE, budget: budget === '' ? null : Number(budget),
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
      <PageHeading title="Find a crop" description="See which crops may suit your district this season." />
      {!canScreen ? (
        <section className="panel form-stack">
          <PanelTitle title={field ? 'Choose a field with a location and size' : 'Add your field first'} icon={MapPin} />
          <p className="muted">We need the state, district, and size of your field to look up crops for you.</p>
          <div><button className="btn btn-primary" type="button" onClick={onSetup}>{field ? 'Go to my fields' : 'Add a field'} <ArrowRight size={17} /></button></div>
        </section>
      ) : (
        <form className="panel crop-search" onSubmit={submit}>
          <div><h2>{field.name}</h2><p>{location(field)} · {area(field)}</p></div>
          <label><span>Planned spending (₹) <span className="optional">· Optional</span></span><input type="number" min="0" step="0.01" value={budget} onChange={(event) => setBudget(event.target.value)} placeholder="e.g. 12000" aria-describedby="spending-help" /></label>
          <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Checking evidence…' : 'Find crops'} <ArrowRight size={17} /></button>
          <small id="spending-help">You can compare crops before you know how much you’ll spend.</small>
        </form>
      )}
      {field && <button className="text-button" type="button" onClick={onPlanting}>I’ve already planted <ArrowRight size={16} /></button>}
      {error && <p className="notice notice-error" role="alert">{error}</p>}
      {busy && <p className="sr-only" role="status">Checking crop evidence…</p>}
      {result && <section className="page-stack crop-results" aria-label="Crop screening results">
        <div className="section-heading"><h2>{insufficient ? 'Crops in our guide' : 'Crops to consider'}</h2><span className="status-tag">{result.inputs.season} season</span></div>
        {insufficient ? <p className="notice" role="status">We couldn’t rank crops for your area this season. You can still record a crop you already know grows there.</p>
          : limited ? <p className="notice notice-caution" role="status">We have little local information for these crops. Ask a local grower or adviser about conditions before deciding what to plant.</p>
            : <p className="muted">Open a crop’s details to see why it appears here. Choosing one opens the planting form.</p>}
        <div className="crop-results-grid">
          {result.recommendations.map((crop) => {
            const tied = crop.suitability_score != null &&
              result.recommendations.some((other) => other.crop_id !== crop.crop_id && other.suitability_score === crop.suitability_score)
            return (
              <article className="panel crop-card" key={crop.crop_id}>
                <div className="crop-card-top">
                  <span className="panel-icon"><Sprout size={23} /></span>
                  {crop.rank && <span className="crop-rank">{tied ? 'Same score as other crops' : 'Rank ' + crop.rank}</span>}
                </div>
                <h3>{crop.crop}</h3>
                {crop.suitability_score != null && <small className="muted">{crop.confidence === 'Limited' ? 'Little local information' : 'Some local information'}</small>}
                {crop.why_this_crop[0] && <p>{crop.why_this_crop[0]}</p>}
                <details>
                  <summary>Why this crop appears</summary>
                  {crop.suitability_score != null && <div className="coverage">
                    <span>{amount.format(crop.suitability_score)} screening points · Information available</span><strong>{Math.round(crop.score_coverage * 100)}%</strong>
                    <progress value={crop.score_coverage} max="1" aria-label="Evidence coverage" />
                  </div>}
                  <ul>{[...crop.why_this_crop, ...crop.limitations].map((reason) => <li key={reason}>{reason}</li>)}</ul>
                  {crop.growth_duration_days?.every(Number.isFinite) && <p>Catalog duration {crop.growth_duration_days.join('–')} days.</p>}
                </details>
                <button className="btn btn-secondary" type="button" onClick={() => onChoose(crop.crop)}>Choose {crop.crop} <ArrowRight size={16} /></button>
              </article>
            )
          })}
        </div>
        <details className="panel evidence-details">
          <summary>How we compared crops</summary>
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
