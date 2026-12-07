# Production foundations

## Authentication and ownership

Set `AUTH_MODE=required` and a long random `JWT_SECRET` outside local
development. `POST /api/auth/register` and `/login` return bearer tokens.
Farmers can only list/use their own farms; `admin` and `advisor` accounts can
review farms. Password reset is two-step:
`/api/auth/password-reset/request` then `/confirm`. Reset secrets are never
emailed; the request endpoint only returns a token in demo mode so a local
operator can copy it to the confirmation request.

The frontend opens on a public welcome page and supports registration with an
email, username, password, and optional phone number. Existing users can log in
with any of those identifiers.

### Google sign-in

Create an OAuth 2.0 **Web application** client in Google Cloud Console.
For the default local setup, register this exact **Authorized redirect URI**.

```text
http://127.0.0.1:8000/api/auth/google/callback
```

Set `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` in the project-root `.env`
file. The backend reads these Google settings from its environment or that file.
Run the API at `http://127.0.0.1:8000` and open the frontend at
`http://localhost:5173`, then select **Continue with Google**. If the Google app
is in testing mode, add your Google account to its test users. [Google OAuth setup](https://developers.google.com/identity/protocols/oauth2/web-server)

For other origins, update `GOOGLE_REDIRECT_URI`, `GOOGLE_FRONTEND_URL`,
`ALLOWED_ORIGINS` in the backend process, and `VITE_API_URL` in the frontend
configuration. Register the exact callback URI with Google. Keep the client
secret on the backend.

For farmer accounts with a matching verified Gmail address, **Continue with
Google** signs in directly and keeps the existing AgroNexus account and farm
records. On the first automatic link, AgroNexus disables the old password and
expires outstanding sessions and reset links because password signup did not
verify mailbox ownership. Already-linked accounts retain their sign-in methods.
Other email domains and privileged accounts still require the current
AgroNexus password when first linking. [Google email verification guidance](https://developers.google.com/identity/sign-in/web/backend-auth)

The in-process rate limiter is intentionally simple and safe for a single
instance. Use an API gateway or shared Redis limiter when horizontally scaling.
Set `ALLOWED_ORIGINS` to the exact frontend origins in hosted environments;
the local defaults allow only the Vite development addresses.

## Databases and backups

Set `DATABASE_URL` to a SQLite database path for each environment. A hosted
PostgreSQL configuration requires a repository adapter and a compatible
migration process. Schema version `2` adds account, reset, weather-cache and
soil-test tables. Migration `003_cultivations.sql` adds cultivation tracking.
SQLite backups can be made with:

```powershell
python -c "from pathlib import Path; from backend.database.maintenance import backup; backup(Path('backend/database/agronexus.db'), Path('backups/agronexus.sqlite'))"
```

Restore by calling `restore(backup, destination)` from
`backend.database.maintenance`. Keep backups outside source control.

## Agricultural data

`GET /api/weather?latitude=...&longitude=...` uses the configured provider with
timeouts, bounded retries and a SQLite cache. Responses identify the provider,
grid coordinates, observation time and freshness when available. The endpoint
reports unavailable weather after provider and cache checks. `POST /api/soil-tests` records
structured farmer-entered lab values against an owned farm.
