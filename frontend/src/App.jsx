import { useEffect, useRef, useState } from 'react'
import { CalendarDays, Camera, ClipboardList, Compass, FlaskConical, LayoutDashboard, LogOut, MapPin, Sprout } from 'lucide-react'
import { api } from './api'
import { Account, Brand, Welcome } from './components/Account'
import { clearSession, readAccount, saveAccount, GOOGLE_VERIFIER } from './session'
import { CropFinder, FarmFields, Overview } from './components/Workspace'
import CultivationPlan from './components/CultivationPlan'
import FieldAdvisor from './components/FieldAdvisor'
import PlantHealth from './components/PlantHealth'
import { CropActivity } from './components/CropCare'
import ResearchLab from './components/ResearchLab'

const pages = [
  { id: 'overview', label: 'Home', icon: LayoutDashboard },
  { id: 'fields', label: 'My fields', icon: MapPin },
  { id: 'crops', label: 'Find a crop', icon: Sprout },
  { id: 'cultivation', label: 'My crop', icon: CalendarDays },
  { id: 'advisor', label: 'Field advisor', icon: Compass },
  { id: 'plant-health', label: 'Plant health', icon: Camera },
  { id: 'activity', label: 'Activity', icon: ClipboardList },
]
const researchPage = { id: 'research', label: 'Research lab', icon: FlaskConical }

function currentPage() {
  const id = window.location.hash.slice(1)
  return id === researchPage.id || pages.some((page) => page.id === id) ? id : 'overview'
}

function Workspace({ account, onSignOut }) {
  const [requestedPage, setPage] = useState(currentPage)
  const [researchEnabled, setResearchEnabled] = useState(false)
  const [fields, setFields] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [fieldId, setFieldId] = useState(() => sessionStorage.getItem('agronexus-plan-field') || '')
  const [cropChoice, setCropChoice] = useState(null)
  const [healthCheck, setHealthCheck] = useState(null)
  const [advisorDraft, setAdvisorDraft] = useState(null)
  const [cropSection, setCropSection] = useState('')
  const [screenings, setScreenings] = useState({})
  const content = useRef(null)
  const navigation = researchEnabled ? [...pages, researchPage] : pages
  const page = requestedPage === 'research' && !researchEnabled ? 'overview' : requestedPage

  useEffect(() => {
    function sync() {
      const next = currentPage()
      setPage(next)
      if (next !== 'plant-health') setHealthCheck(null)
      if (next !== 'advisor') setAdvisorDraft(null)
      if (next !== 'cultivation') setCropSection('')
      window.scrollTo(0, 0)
      content.current?.focus({ preventScroll: true })
    }
    window.addEventListener('hashchange', sync)
    return () => window.removeEventListener('hashchange', sync)
  }, [])

  useEffect(() => {
    let current = true
    api.getResearchStatus().then(({ enabled }) => {
      if (current) setResearchEnabled(enabled)
    }).catch(() => {
      if (current) setResearchEnabled(false)
    })
    return () => { current = false }
  }, [])

  useEffect(() => {
    let current = true
    api.listOwnedFarms().then((farms) => {
      if (!current) return
      setFields(farms.flatMap(({ fields: farmFields, ...farm }) =>
        farmFields.map((field) => ({ ...field, farm }))))
    }).catch((err) => {
      if (!current) return
      if (err.status === 401) onSignOut('Your session ended. Sign in to continue.')
      else setError(err.message)
    })
    return () => { current = false }
  }, [retry, onSignOut])

  const field = fields?.find((item) => item.field_id === fieldId)
    ?? fields?.find((item) => item.active) ?? fields?.[0]

  function navigate(next, section = '') {
    if (next === 'cultivation') setCropSection(section)
    window.location.hash = next
  }

  function selectField(id) {
    if (healthCheck && healthCheck.fieldId !== id) setHealthCheck(null)
    sessionStorage.setItem('agronexus-plan-field', id)
    setFieldId(id)
  }

  function saveField(response, details) {
    const { farm_id, field_id } = response
    const { field_name, area_hectares, ...farm } = details
    const newField = {
      field_id, farm_id, name: field_name, area_hectares, active: true,
      latitude: farm.latitude, longitude: farm.longitude, farm: { ...farm, farm_id },
    }
    setFields((items) => [newField, ...(items ?? [])])
    selectField(field_id)
    navigate('overview')
  }

  function chooseCrop(crop, decisionBatchId = null) {
    setCropChoice({ fieldId: field.field_id, crop, decisionBatchId })
    navigate('cultivation')
  }

  const name = account.username || account.email || 'Farmer'
  const initial = name.trim().charAt(0).toUpperCase()
  const title = navigation.find((item) => item.id === page).label
  const usesFields = page !== 'plant-health' && page !== 'research'

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content" onClick={(event) => {
        event.preventDefault()
        content.current?.focus()
      }}>Skip to content</a>
      <aside className="sidebar">
        <Brand href="#overview" />
        <nav aria-label="Farm navigation" className={researchEnabled ? 'nav-with-research' : undefined}>
          {navigation.map(({ id, label, icon: Icon }) => (
            <a key={id} href={'#' + id} aria-current={page === id ? 'page' : undefined}>
              <Icon aria-hidden="true" size={19} />
              <span>{label}</span>
            </a>
          ))}
        </nav>
        <div className="sidebar-account">
          <span className="avatar" aria-hidden="true">{initial}</span>
          <span className="account-name">{name}</span>
          <button className="icon-button" type="button" onClick={() => onSignOut()} aria-label="Sign out" title="Sign out">
            <LogOut size={18} />
          </button>
        </div>
      </aside>
      <div className="app-body">
        <header className="toolbar">
          <span className="toolbar-title">{title}</span>
          {page !== 'research' && fields?.length > 0 && (
            <label className="field-picker">
              <MapPin size={16} aria-hidden="true" />
              <span className="field-picker-label">Field</span>
              <select value={field?.field_id ?? ''} onChange={(event) => selectField(event.target.value)}>
                {fields.map((item) => (
                  <option key={item.field_id} value={item.field_id}>
                    {item.name === item.farm.name ? item.name : item.name + ' · ' + item.farm.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          <button className="icon-button mobile-signout" type="button" onClick={() => onSignOut()} aria-label="Sign out">
            <LogOut size={18} />
          </button>
        </header>
        <main className="workspace" id="main-content" tabIndex={-1} ref={content}>
          {usesFields && error && (
            <div className="notice notice-error" role="alert">
              <p>{error}</p>
              <button className="btn btn-secondary" type="button" onClick={() => {
                setError('')
                setRetry((value) => value + 1)
              }}>Retry</button>
            </div>
          )}
          {usesFields && !fields && !error && <p className="panel loading" role="status">Loading your fields…</p>}
          {fields && (
            <>
              {page === 'overview' && <Overview key={field?.field_id} field={field} fields={fields} navigate={navigate} />}
              {page === 'fields' && <FarmFields fields={fields} field={field} onSelect={(id) => {
                selectField(id)
                navigate('overview')
              }} onSave={saveField} />}
              {page === 'crops' && (
                <CropFinder key={field?.field_id} field={field}
                  screening={screenings[field?.field_id]} onSetup={() => navigate('fields')} onChoose={chooseCrop}
                  onPlanting={() => navigate('cultivation')}
                  onScreen={(screening) => setScreenings((items) => ({ ...items, [field.field_id]: screening }))} />
              )}
              {page === 'cultivation' && (
                <CultivationPlan key={field?.field_id} field={field}
                  preferredSection={cropSection}
                  selectedCrop={cropChoice?.fieldId === field?.field_id ? cropChoice?.crop : ''}
                  selectedDecisionBatchId={cropChoice?.fieldId === field?.field_id ? cropChoice?.decisionBatchId : null}
                  onCultivationStarted={() => setCropChoice((choice) => choice?.fieldId === field?.field_id ? null : choice)}
                  onFarmSetup={() => navigate('fields')} onCropSelection={() => navigate('crops')}
                  onOpenAdvisor={() => navigate('advisor')}
                  onCheckPhoto={(plan) => {
                    setHealthCheck({ crop: plan.crop_name, cultivationId: plan.id, fieldId: plan.field_id })
                    navigate('plant-health')
                  }} />
              )}
              {page === 'advisor' && (
                <FieldAdvisor key={field?.field_id} field={field}
                  initialDraft={advisorDraft}
                  onClearDraft={() => setAdvisorDraft(null)}
                  onAddField={() => navigate('fields')}
                  onCheckPhoto={() => navigate('plant-health')}
                  onOpenCrop={() => navigate('cultivation')}
                  onOpenActivity={() => navigate('activity')} />
              )}
            </>
          )}
          {page === 'plant-health' && (
            <PlantHealth key={healthCheck?.cultivationId} preferredCrop={healthCheck?.crop}
              cultivationId={healthCheck?.cultivationId} onDetach={() => setHealthCheck(null)}
              onBackToCrop={() => {
                if (healthCheck?.fieldId) selectField(healthCheck.fieldId)
                navigate('cultivation', 'care')
              }}
              onOpenAdvisor={(result) => {
                const findings = (result.findings || []).map((f) => f.name).join(', ')
                const topScore = Math.max(0, ...(result.findings || []).map((f) => Number(f.score) || 0))
                const condition = result.status === 'possible_problem'
                  ? (topScore >= 0.7 ? 'high' : 'moderate')
                  : result.status === 'healthy_appearance' ? 'none' : ''
                setAdvisorDraft({
                  focus: 'crop_protection',
                  crop: result.crop || '',
                  condition,
                  notes: findings ? `Photo check spotted: ${findings}` : '',
                  summary: findings
                    ? `${result.crop || 'Crop'} photo showed signs similar to: ${findings}.`
                    : `${result.crop || 'Crop'} photo check (${result.status.replaceAll('_', ' ')}).`,
                })
                if (healthCheck?.fieldId) selectField(healthCheck.fieldId)
                navigate('advisor')
              }} />
          )}
          {page === 'activity' && <CropActivity />}
          {page === 'research' && <ResearchLab />}
        </main>
      </div>
    </div>
  )
}

export default function App() {
  const [account, setAccount] = useState(readAccount)
  const [authView, setAuthView] = useState(null)
  const [googleError, setGoogleError] = useState('')
  const [googleLink, setGoogleLink] = useState(null)
  const [googlePending, setGooglePending] = useState(false)
  const callbackHandled = useRef(false)

  function signIn(result) {
    setAccount(saveAccount(result))
    setAuthView(null)
    setGoogleLink(null)
    setGoogleError('')
  }

  const signOut = useRef((message = '') => {
    clearSession()
    setAccount(null)
    setAuthView(message ? 'login' : null)
    setGoogleError(message)
    window.history.replaceState(null, '', window.location.pathname + window.location.search)
  }).current

  useEffect(() => {
    const fragment = new URLSearchParams(window.location.hash.slice(1))
    const code = fragment.get('google_code')
    const error = fragment.get('google_error')
    if ((!code && !error) || callbackHandled.current) return
    callbackHandled.current = true
    window.history.replaceState(null, '', window.location.pathname + window.location.search)
    const verifier = sessionStorage.getItem(GOOGLE_VERIFIER)
    sessionStorage.removeItem(GOOGLE_VERIFIER)
    setAuthView('login')
    if (error || !verifier) {
      setGoogleError(error || 'Complete Google sign-in in the tab where you started it.')
      return
    }
    setGooglePending(true)
    api.exchangeGoogleSignIn(code, verifier).then((result) => {
      if (result.requires_password) setGoogleLink({ code, verifier, email: result.email })
      else signIn(result)
    }).catch((err) => setGoogleError(err.message)).finally(() => setGooglePending(false))
  }, [])

  if (account && !authView) return <Workspace account={account} onSignOut={signOut} />
  if (!authView) return <Welcome onLogin={() => setAuthView('login')} onJoin={() => setAuthView('register')} />

  return (
    <Account key={googleLink ? 'link' : authView} mode={authView} onMode={setAuthView} onSuccess={signIn}
      googleError={googleError} googleLink={googleLink} googlePending={googlePending} onBack={() => {
        setAuthView(null)
        setGoogleLink(null)
        setGoogleError('')
      }} />
  )
}
