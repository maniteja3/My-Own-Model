import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import keycloak from './keycloak'

async function startApp() {
  try {
    const authenticated = await keycloak.init({
      onLoad: 'login-required',
      pkceMethod: 'S256',
      checkLoginIframe: false,
    })

    if (authenticated) {
      createRoot(document.getElementById('root')).render(
        <StrictMode>
          <App />
        </StrictMode>,
      )
    }
  } catch (error) {
    console.error('Keycloak initialization failed:', error)
    document.getElementById('root').innerText =
      'Unable to connect to HELIOS authentication.'
  }
}

startApp()
