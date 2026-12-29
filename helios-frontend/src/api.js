import keycloak, { KEYCLOAK_CONFIG } from './keycloak'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')
const API_AUDIENCE =
  import.meta.env.VITE_HELIOS_API_AUDIENCE || 'helios-api'
const EXPECTED_ISSUER = `${KEYCLOAK_CONFIG.url.replace(/\/+$/, '')}/realms/${KEYCLOAK_CONFIG.realm}`

function getUnauthorizedHint() {
  const claims = keycloak.tokenParsed
  if (!claims) {
    return 'Keycloak did not provide access-token claims; sign out and sign in again.'
  }
  if (claims.iss !== EXPECTED_ISSUER) {
    return 'The current access token has a different issuer than the API expects.'
  }
  if (claims.azp !== KEYCLOAK_CONFIG.clientId) {
    return 'The current access token was not issued to the configured HELIOS client. Check the Keycloak client ID setting.'
  }

  const audiences =
    typeof claims.aud === 'string'
      ? [claims.aud]
      : Array.isArray(claims.aud)
        ? claims.aud
        : []
  if (!audiences.includes(API_AUDIENCE)) {
    return `The current access token is missing the required "${API_AUDIENCE}" audience. Check the Audience mapper on the helios-frontend client, then sign in again.`
  }

  if (
    typeof claims.exp !== 'number' ||
    claims.exp * 1000 < Date.now() - 30000
  ) {
    return 'The current access token is expired or has no valid expiry; sign in again.'
  }

  return 'The token issuer, audience, and expiry look correct locally. Check the API signing-key configuration and confirm the request reaches the expected API instance.'
}

export async function apiRequest(endpoint, options = {}) {
  if (!keycloak.authenticated) {
    throw new Error('User is not authenticated')
  }

  await keycloak.updateToken(30)

  const headers = new Headers(options.headers)
  headers.set('Accept', 'application/json')
  if (options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  headers.set('Authorization', `Bearer ${keycloak.token}`)

  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    ...options,
    headers,
  })

  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    const detail = error.detail || `API error: ${response.status}`
    if (response.status === 401) {
      throw new Error(`${detail} ${getUnauthorizedHint()}`)
    }
    throw new Error(detail)
  }

  if (response.status === 204) {
    return null
  }

  return response.json()
}
