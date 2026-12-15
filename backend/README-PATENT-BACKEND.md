# AgroNexus A0–A6 in the main backend

The final-draft synthetic tomato workflow now belongs to the main application. Use the normal `backend.main:app` launch; do not start a separate patent server. V2 decision creation, outcome mutation and old V2 benchmark endpoints return 410. Historical V2 records remain readable, and crop recommendation, cultivation and plant-health routes are unchanged. The old Research Lab screen is hidden because its V2 response format cannot represent revised results.

Optional local research setup (PowerShell, in the existing project):

```powershell
$env:AGRONEXUS_PATENT_DB = Join-Path $env:TEMP 'agronexus-patent-research.sqlite3'
$env:AGRONEXUS_PATENT_TOKEN = [Guid]::NewGuid().ToString('N') + [Guid]::NewGuid().ToString('N')
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Use the operator token privately and inspect `http://127.0.0.1:8000/docs` for `/patent/v3/{scope}`: decisions, actual executions, revised observations/ACER, independent attribution, promotion, and point-in-time history. Do not expose the synthetic operator API publicly. The research DB must not be your existing AgroNexus DB. SQLite records are append-only. Profile promotions retain gated attempt history and use atomic parent-version checks. The demo and tests are synthetic; this does not establish field performance or supply matched B00–B11 Section 8 results.

```powershell
python -B -m unittest discover -s tests -p 'test_patent_*.py' -v
```
