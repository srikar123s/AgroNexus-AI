import { api } from './api'

export const GOOGLE_VERIFIER = 'agronexus-google-verifier'
const ACCOUNT_KEY = 'agronexus-user'
const TOKEN_KEY = 'agronexus-access-token'

function clearFieldPreferences() {
  localStorage.removeItem('agronexus-v2-farm')
  sessionStorage.removeItem('agronexus-plan-field')
  sessionStorage.removeItem('agronexus-plan-history')
}

export function readAccount() {
  if (!localStorage.getItem(TOKEN_KEY)) return null
  try {
    return JSON.parse(localStorage.getItem(ACCOUNT_KEY)) ?? {}
  } catch {
    return {}
  }
}

export function saveAccount(result) {
  const { access_token: token, ...account } = result
  if (readAccount()?.user_id !== account.user_id) clearFieldPreferences()
  localStorage.setItem(TOKEN_KEY, token)
  localStorage.setItem(ACCOUNT_KEY, JSON.stringify(account))
  return account
}

export function clearSession() {
  api.logout()
  localStorage.removeItem(ACCOUNT_KEY)
  sessionStorage.removeItem(GOOGLE_VERIFIER)
  clearFieldPreferences()
}
