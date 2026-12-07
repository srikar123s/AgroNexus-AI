import { useEffect, useRef, useState } from 'react'
import { CalendarDays, FlaskConical, LayoutDashboard, LogOut, MapPin, Sprout } from 'lucide-react'
import { api } from './api'
import { Account, Brand, Welcome } from './components/Account'
import { clearSession, readAccount, saveAccount, GOOGLE_VERIFIER } from './session'
import { CropFinder, FarmFields, Overview, Research } from './components/Workspace'
import CultivationPlan from './components/CultivationPlan'

const pages = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'fields', label: 'My fields', icon: MapPin },
  { id: 'crops', label: 'Crop finder', icon: Sprout },
  { id: 'cultivation', label: 'Cultivation', icon: CalendarDays },
  { id: 'research', label: 'Research lab', icon: FlaskConical },
]

function currentPage() {
  const id = window.location.hash.slice(1)
  return pages.find((page) => page.id === id)?.id ?? 'overview'
}

function Workspace({ account, onSignOut }) {
  const [page, setPage] = useState(currentPage)
  const [fields, setFields] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [fieldId, setFieldId] = useState(() => sessionStorage.getItem('agronexus-plan-field') || '')
  const [cropChoice, setCropChoice] = useState(null)
  const [screenings, setScreenings] = useState({})
  const [budgets, setBudgets] = useState({})
  const content = useRef(null)

  useEffect(() => {
    function sync() {
      setPage(currentPage())
      window.scrollTo(0, 0)
      content.current?.focus({ preventScroll: true })
    }
    window.addEventListener('hashchange', sync)
    return () => window.removeEventListener('hashchange', sync)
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

  function navigate(next) {
    window.location.hash = next
  }

  function selectField(id) {
    sessionStorage.setItem('agronexus-plan-field', id)
    setFieldId(id)
  }

  function saveField(response, details, budget) {
    const { farm_id, field_id } = response
    const { field_name, area_hectares, ...farm } = details
    const newField = {
      field_id, farm_id, name: field_name, area_hectares, active: true,
      latitude: farm.latitude, longitude: farm.longitude, farm: { ...farm, farm_id },
    }
    setFields((items) => [newField, ...(items ?? [])])
    setBudgets((items) => ({ ...items, [field_id]: budget }))
    selectField(field_id)
    navigate('crops')
  }

  function chooseCrop(crop) {
    setCropChoice({ fieldId: field.field_id, crop })
    navigate('cultivation')
  }

  const name = account.username || account.email || 'Farmer'
  const initial = name.trim().charAt(0).toUpperCase()
  const title = pages.find((item) => item.id === page).label

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content" onClick={(event) => {
        event.preventDefault()
        content.current?.focus()
      }}>Skip to content</a>
      <aside className="sidebar">
        <Brand href="#overview" />
        <nav aria-label="Workspace navigation">
          {pages.map(({ id, label, icon: Icon }) => (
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
          {fields?.length > 0 && (
            <label className="field-picker">
              <MapPin size={16} aria-hidden="true" />
              <span className="sr-only">Current field</span>
              <select value={field?.field_id ?? ''} onChange={(event) => selectField(event.target.value)}>
                {fields.map((item) => <option key={item.field_id} value={item.field_id}>{item.name} · {item.farm.name}</option>)}
              </select>
            </label>
          )}
          <button className="icon-button mobile-signout" type="button" onClick={() => onSignOut()} aria-label="Sign out">
            <LogOut size={18} />
          </button>
        </header>
        <main className="workspace" id="main-content" tabIndex={-1} ref={content}>
          {page !== 'research' && error && (
            <div className="notice notice-error" role="alert">
              <p>{error}</p>
              <button className="btn btn-secondary" type="button" onClick={() => {
                setError('')
                setRetry((value) => value + 1)
              }}>Retry</button>
            </div>
          )}
          {page !== 'research' && !fields && !error && <p className="panel loading" role="status">Loading your fields…</p>}
          {fields && (
            <>
              {page === 'overview' && <Overview key={field?.field_id} field={field} fields={fields} navigate={navigate} />}
              {page === 'fields' && <FarmFields fields={fields} field={field} onSelect={selectField} onSave={saveField} />}
              {page === 'crops' && (
                <CropFinder key={field?.field_id} field={field} initialBudget={budgets[field?.field_id]}
                  screening={screenings[field?.field_id]} onSetup={() => navigate('fields')} onChoose={chooseCrop}
                  onScreen={(screening) => setScreenings((items) => ({ ...items, [field.field_id]: screening }))} />
              )}
              {page === 'cultivation' && (
                <CultivationPlan key={field?.field_id} field={field}
                  selectedCrop={cropChoice?.fieldId === field?.field_id ? cropChoice?.crop : ''}
                  onCultivationStarted={() => setCropChoice((choice) => choice?.fieldId === field?.field_id ? null : choice)}
                  onFarmSetup={() => navigate('fields')} onCropSelection={() => navigate('crops')} />
              )}
            </>
          )}
          {page === 'research' && <Research />}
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
