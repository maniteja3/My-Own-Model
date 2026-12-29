# HELIOS AI web client

The React/Vite client provides Keycloak sign-in, user-scoped conversation
history, and a responsive chat interface backed by the HELIOS FastAPI service.
It sends requests to the API with the current Keycloak access token; tokens are
not written to browser storage by this application code or logged to the
console.

## Local setup

Node.js and npm are required. From PowerShell:

```powershell
Set-Location .\helios-frontend
npm ci
Copy-Item .env.example .env.local
npm run dev -- --host localhost
```

Open the Vite URL, normally `http://localhost:5173`. The default development
settings use Keycloak at `http://localhost:8081`, realm `helios`, client
`helios-frontend`, and the API at `http://127.0.0.1:8000`. Ensure the Keycloak
client allows the local Vite redirect URI and web origin. The API's development
CORS allowlist permits `http://localhost:5173`.
For the logout button, also allow `http://localhost:5173/` in the Keycloak
client's **Valid post logout redirect URIs**.

Change the `VITE_*` values in `.env.local` to point to different local
services. These values are bundled into browser code and must never contain
secrets. Keycloak must issue an access token whose issuer matches the API
configuration and whose audience includes `helios-api`. On 401 responses, the
client compares the already-parsed issuer, audience, and expiry locally to
show a targeted hint; it never logs or displays the token itself. The frontend
uses Keycloak's normal login scope. Configure the Audience mapper in the
`helios-frontend` client's dedicated scope so the API audience is included
without requesting an optional scope.

Run the frontend checks from this directory:

```powershell
npm run lint
npm run build
```

The chat UI caps prompts at 100 characters to fit HELIOS's small
character-level context and requests up to 40 generated tokens. Older
conversations are loaded from the authenticated API. This is an educational
model; generated text can be incoherent or incorrect.
