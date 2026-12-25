const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')

async function request(path, options = {}) {
  const token = localStorage.getItem('agronexus-access-token')
  let response
  try {
    response = await fetch(API_BASE + path, {
      ...options,
      headers: {
        Accept: 'application/json',
        ...(options.body ? { 'Content-Type': 'application/json' } : {}),
        ...(token ? { Authorization: 'Bearer ' + token } : {}),
        ...options.headers,
      },
    })
  } catch {
    throw new Error('Couldn’t reach AgroNexus. Check your connection and try again.')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok || body === null) {
    const detail = Array.isArray(body?.detail)
      ? body.detail.map((item) => item.msg || item.type || 'Invalid value').join('. ')
      : body?.detail
    const message = typeof detail === 'string' && detail
      ? detail
      : 'AgroNexus could not complete the request. Please try again.'
    throw Object.assign(new Error(message), { status: response.status })
  }
  return body
}

export const api = {
  googleSignInUrl: (challenge) => {
    const params = new URLSearchParams({ browser_challenge: challenge, frontend_origin: window.location.origin })
    return `${API_BASE}/api/auth/google/start?${params}`
  },
  exchangeGoogleSignIn: (code, verifier, password) => request('/api/auth/google/exchange', {
    method: 'POST', body: JSON.stringify({ code, verifier, password }),
  }),
  register: async (data) => {
    const payload = {
      ...data,
      email: data.email?.trim() || null,
      username: data.username?.trim() || null,
      phone: data.phone?.trim() || null,
    }
    const result = await request('/api/auth/register', { method: 'POST', body: JSON.stringify(payload) })
    if (result.access_token) localStorage.setItem('agronexus-access-token', result.access_token)
    return result
  },
  login: async (data) => {
    const result = await request('/api/auth/login', { method: 'POST', body: JSON.stringify(data) })
    if (result.access_token) localStorage.setItem('agronexus-access-token', result.access_token)
    return result
  },
  logout: () => localStorage.removeItem('agronexus-access-token'),
  requestPasswordReset: (data) =>
    request('/api/auth/password-reset/request', { method: 'POST', body: JSON.stringify(data) }),
  confirmPasswordReset: (data) =>
    request('/api/auth/password-reset/confirm', { method: 'POST', body: JSON.stringify(data) }),
  getWeather: (latitude, longitude) => request(`/api/weather?latitude=${latitude}&longitude=${longitude}`),
  getHealth: () => request('/api/health'),
  getLocations: (stateName = '', districtName = '', villageName = '', blockName = '') => {
    const params = new URLSearchParams()
    if (stateName) params.set('state_name', stateName)
    if (districtName) params.set('district_name', districtName)
    if (villageName) params.set('village_name', villageName)
    if (blockName) params.set('block_name', blockName)
    const qs = params.toString()
    return request(`/api/locations${qs ? `?${qs}` : ''}`)
  },
  getCropIntelligence: ({
    state_name = 'Kerala',
    district_name = 'Wayanad',
    village_name = 'Achooranam',
    soil_type = 'loamy',
    water_source = 'Borewell & Rainfed',
    area_hectares = 2.0,
    selected_crop = '',
    crop_stage = 'flowering',
    budget = 50000,
    season = 'Kharif',
  } = {}) => {
    const params = new URLSearchParams({
      state_name: state_name || 'Kerala',
      district_name: district_name || 'Wayanad',
      village_name: village_name || '',
      soil_type: soil_type || 'loamy',
      water_source: water_source || 'Borewell & Rainfed',
      area_hectares: String(area_hectares || 2.0),
      crop_stage: crop_stage || 'flowering',
      budget: String(budget || 50000),
      season: season || 'Kharif',
    })
    if (selected_crop) params.set('selected_crop', selected_crop)
    return request(`/api/crop-intelligence?${params.toString()}`)
  },
  recommendCrops: (data) =>
    request('/api/evidence/recommend-crops', { method: 'POST', body: JSON.stringify(data) }),
  recommendFarmerCrops: (data) =>
    request('/api/crops/recommendations', { method: 'POST', body: JSON.stringify(data) }),
  recommendIntelligentCrops: (data) =>
    request('/api/crops/intelligent-recommend', { method: 'POST', body: JSON.stringify(data) }),
  getPlantHealthCrops: () => request('/api/plant-health/crops'),
  checkPlantPhoto: (crop, photo, signal, cultivationId) =>
    request('/api/plant-health/check?' + new URLSearchParams({
      crop, ...(cultivationId ? { cultivation_id: cultivationId } : {}),
    }), {
      method: 'POST', body: photo, signal, headers: { 'Content-Type': photo.type || 'application/octet-stream' },
    }),
  getScoringConfig: () => request('/api/config/scoring'),
  updateScoringConfig: (data) =>
    request('/api/config/scoring', { method: 'PUT', body: JSON.stringify(data) }),
  getErp: (decisionType = 'disease_intervention') =>
    request(`/api/erp/${encodeURIComponent(decisionType)}`),
  createFarm: (data) =>
    request('/api/farms', { method: 'POST', body: JSON.stringify(data) }),
  listFarms: () => request('/api/farms'),
  listOwnedFarms: () => request('/api/farms?owned=true'),
  listCultivations: (fieldId) => request(`/api/fields/${encodeURIComponent(fieldId)}/cultivations`),
  getActiveCultivation: (fieldId) =>
    request(`/api/fields/${encodeURIComponent(fieldId)}/active-cultivation`),
  getCultivationPlan: (id) => request(`/api/cultivations/${encodeURIComponent(id)}/plan`),
  getPrecisionAdvisory: (id) => request(`/api/cultivations/${encodeURIComponent(id)}/precision-advisory`),
  syncPrecisionTasks: (id) =>
    request(`/api/cultivations/${encodeURIComponent(id)}/precision-tasks/sync`, { method: 'POST' }),
  getAssistantStatus: () => request('/api/assistant/status'),
  askAssistant: (data) =>
    request('/api/assistant/ask', { method: 'POST', body: JSON.stringify(data) }),
  startCultivation: (data, key) =>
    request('/api/cultivations', {
      method: 'POST', headers: { 'Idempotency-Key': key }, body: JSON.stringify(data),
    }),
  submitCultivationHarvest: (id, data, key) =>
    request(`/api/cultivations/${encodeURIComponent(id)}/harvest`, {
      method: 'POST', headers: { 'Idempotency-Key': key }, body: JSON.stringify(data),
    }),
  logCultivationEvent: (id, data, key) =>
    request(`/api/cultivations/${encodeURIComponent(id)}/events`, {
      method: 'POST', headers: { 'Idempotency-Key': key }, body: JSON.stringify(data),
    }),
  getCropCare: (id) => request('/api/cultivations/' + encodeURIComponent(id) + '/care'),
  requestCropAdvice: (id, data, key) =>
    request('/api/cultivations/' + encodeURIComponent(id) + '/care', {
      method: 'POST', headers: { 'Idempotency-Key': key }, body: JSON.stringify(data),
    }),
  confirmCropCare: (id, decisionId) =>
    request('/api/cultivations/' + encodeURIComponent(id) + '/care/' + encodeURIComponent(decisionId) + '/work', {
      method: 'POST',
    }),
  recordCropFollowup: (id, decisionId, data, key) =>
    request('/api/cultivations/' + encodeURIComponent(id) + '/care/' + encodeURIComponent(decisionId) + '/followup', {
      method: 'POST', headers: { 'Idempotency-Key': key }, body: JSON.stringify(data),
    }),
  getCropActivity: () => request('/api/crop-care/activity'),
  getFieldAdvisorOverview: (fieldId, focus = 'crop_protection') =>
    request(`/api/field-advisor/overview?field_id=${encodeURIComponent(fieldId)}&focus=${encodeURIComponent(focus)}`),
  requestFieldAdvice: (data, key) =>
    request('/api/field-advisor/advise', {
      method: 'POST', headers: { 'Idempotency-Key': key }, body: JSON.stringify(data),
    }),
  recordFieldWork: (adviceId, data) =>
    request(`/api/field-advisor/advice/${encodeURIComponent(adviceId)}/work`, {
      method: 'POST', body: JSON.stringify(data),
    }),
  submitFieldFeedback: (adviceId, data, key) =>
    request(`/api/field-advisor/advice/${encodeURIComponent(adviceId)}/feedback`, {
      method: 'POST', headers: { 'Idempotency-Key': key }, body: JSON.stringify(data),
    }),
  restoreFieldPriorities: (data) =>
    request('/api/field-advisor/priorities/restore', {
      method: 'POST', body: JSON.stringify(data),
    }),
  getFieldAdvisorActivity: () => request('/api/field-advisor/activity'),
  listSoilTests: (farmId = '') =>
    request(`/api/soil-tests${farmId ? `?farm_id=${encodeURIComponent(farmId)}` : ''}`),
  createSoilTest: (data) =>
    request('/api/soil-tests', { method: 'POST', body: JSON.stringify(data) }),
  getResearchStatus: () => request('/api/research/status'),
  runResearchBenchmark: (data) =>
    request('/api/research/benchmarks', { method: 'POST', body: JSON.stringify(data) }),
  makeDecision: (data) =>
    request('/api/decisions', { method: 'POST', body: JSON.stringify(data) }),
  listDecisions: (farmId = '') =>
    request(`/api/decisions${farmId ? `?farm_id=${encodeURIComponent(farmId)}` : ''}`),
  getDecisionDetail: (id) => request(`/api/decisions/${encodeURIComponent(id)}`),
  recordOutcome: (id, data) =>
    request(`/api/decisions/${encodeURIComponent(id)}/outcome`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getAcerLedger: (decisionType = 'disease_intervention') =>
    request(`/api/acer?decision_type=${encodeURIComponent(decisionType)}`),
}
