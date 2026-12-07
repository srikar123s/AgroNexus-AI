import { useState } from 'react'
import { ArrowLeft, ArrowRight, BookOpen, MapPin, Sprout } from 'lucide-react'
import { api } from '../api'
import { GOOGLE_VERIFIER } from '../session'

export function Brand({ href = '#overview' }) {
  return (
    <a className="brand" href={href}>
      <span className="brand-mark"><Sprout size={23} strokeWidth={1.8} aria-hidden="true" /></span>
      <span>AgroNexus<span className="brand-ai"> AI</span></span>
    </a>
  )
}

export function Welcome({ onLogin, onJoin }) {
  return (
    <main className="welcome">
      <header className="welcome-header">
        <Brand href="#" />
        <button className="btn btn-secondary" type="button" onClick={onLogin}>Sign in <ArrowRight size={16} /></button>
      </header>
      <section className="welcome-hero">
        <div className="welcome-content">
          <span className="welcome-label"><Sprout size={17} aria-hidden="true" /> Farm planning and cultivation</span>
          <h1>From choosing a crop to bringing in the harvest.</h1>
          <p>Find crops suited to your district, plan the season, and keep track of what happens in your fields.</p>
          <button className="btn btn-primary" type="button" onClick={onJoin}>Create your account <ArrowRight size={18} /></button>
        </div>
        <div className="welcome-image" role="img" aria-label="Green cultivated fields in Kerala" />
      </section>
      <div className="welcome-features">
        <div><MapPin /><div><strong>Plan for your field</strong><p>Use district and seasonal evidence to compare crops.</p></div></div>
        <div><Sprout /><div><strong>Manage the season</strong><p>See planting details and available crop guidance.</p></div></div>
        <div><BookOpen /><div><strong>Keep a field diary</strong><p>Record observations, work done, and harvests.</p></div></div>
      </div>
    </main>
  )
}

const toHex = (bytes) => Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('')

export function Account({ mode, onMode, onSuccess, onBack, googleError, googleLink, googlePending }) {
  const [form, setForm] = useState({ email: '', username: '', phone: '', password: '' })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const registering = mode === 'register'
  const disabled = busy || googlePending

  const update = (event) => setForm({ ...form, [event.target.name]: event.target.value })

  async function google() {
    setError('')
    setBusy(true)
    try {
      const verifier = toHex(crypto.getRandomValues(new Uint8Array(32)))
      const challenge = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(verifier))
      sessionStorage.setItem(GOOGLE_VERIFIER, verifier)
      window.location.assign(api.googleSignInUrl(toHex(new Uint8Array(challenge))))
    } catch {
      setError('Open AgroNexus on localhost or HTTPS to use Google sign-in.')
      setBusy(false)
    }
  }

  async function submit(event) {
    event.preventDefault()
    setError('')
    setBusy(true)
    try {
      if (googleLink) {
        onSuccess(await api.exchangeGoogleSignIn(googleLink.code, googleLink.verifier, form.password))
      } else if (registering) {
        onSuccess(await api.register(form))
      } else {
        onSuccess(await api.login({ email: form.email.trim(), password: form.password }))
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const title = googleLink ? 'Link your Google account' : registering ? 'Create your account' : 'Sign in to AgroNexus'

  return (
    <main className="account-page">
      <div className="account-content">
        <Brand href="#" />
        <div className="account-card">
          <button className="text-button back-button" type="button" disabled={disabled} onClick={onBack}><ArrowLeft size={17} /> Back to AgroNexus</button>
          <h1>{title}</h1>
          {googleLink && <p>Enter your AgroNexus password to link {googleLink.email}.</p>}
          {googlePending && <p className="notice" role="status">Completing Google sign-in…</p>}
          {(error || googleError) && <p className="notice notice-error" role="alert">{error || googleError}</p>}
          <form className="form-stack" onSubmit={submit}>
            {!googleLink && (
              registering ? <>
                <label>Username<input name="username" autoComplete="username" minLength={3} maxLength={40} required value={form.username} onChange={update} /></label>
                <label>Email address<input name="email" type="email" autoComplete="email" maxLength={254} required value={form.email} onChange={update} /></label>
                <label><span>Phone <span className="optional">(optional)</span></span><input name="phone" type="tel" autoComplete="tel" minLength={7} maxLength={20} value={form.phone} onChange={update} /></label>
              </> : <label>Email, username, or phone<input name="email" autoComplete="username" required maxLength={254} value={form.email} onChange={update} /></label>
            )}
            <label>Password<input name="password" type="password" required minLength={8} maxLength={128} autoComplete={registering ? 'new-password' : 'current-password'} value={form.password} onChange={update} /></label>
            <button className="btn btn-primary" type="submit" disabled={disabled}>
              {busy ? 'Please wait…' : googleLink ? 'Link and sign in' : registering ? 'Create account' : 'Sign in'} <ArrowRight size={17} />
            </button>
          </form>
          {!googleLink && <>
            <div className="account-divider"><span>or</span></div>
            <button className="btn btn-secondary google-button" type="button" disabled={disabled} onClick={google}>
              <b aria-hidden="true">G</b> Continue with Google
            </button>
            <p className="account-switch">{registering ? 'Already have an account? ' : 'New to AgroNexus? '}
              <button className="text-button" type="button" disabled={disabled} onClick={() => onMode(registering ? 'login' : 'register')}>
                {registering ? 'Sign in' : 'Create an account'}
              </button>
            </p>
          </>}
        </div>
      </div>
      <div className="account-image" role="img" aria-label="Green cultivated fields in Kerala" />
    </main>
  )
}
