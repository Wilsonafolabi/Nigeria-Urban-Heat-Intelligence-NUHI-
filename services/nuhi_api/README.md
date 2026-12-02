# NUHI Forecasting API

## Start

From the NUHI project root, with the `diactricsenv` environment active:

```powershell
pip install -r services/nuhi_api/requirements.txt
uvicorn app.main:app --app-dir services/nuhi_api --host 127.0.0.1 --port 8888 --reload
```

## Endpoints

- `GET /`
- `GET /health/live`
- `GET /health/ready`
- `GET /api/v1/models`
- `POST /api/v1/forecast`

The forecast endpoint currently accepts the complete 82-feature vector used by the saved No-ONI LightGBM models. It does not yet perform raw weather ingestion or feature engineering.

Interactive API documentation: `http://127.0.0.1:8888/docs`

## Jev shadow evaluation

After the historical daily pipeline commits the original PPO allocation, the
API submits a separate shadow-only evaluation to TypeSafe System One at
`POST https://api.typesafe.ai/v1/systemone`, pinned to `jev-1.14.0`. It sends
the forecast date, each city's supplied predicted mean and maximum, forecast
risk, training-derived P90 threshold, PPO units, optional previous units, and
allocation summary. It does not send population, vulnerability, demographic,
or infrastructure claims.

One request contains independent typed questions: Noul judgments for risk
alignment, geographic neglect, geographic imbalance, and city-specific
potential under-allocation; a Score rubric for resource adequacy; and Choice
judgments for the most concerning city and the observed concern basis. Choice
and Score probabilities and confidence are retained; Noul returns the
documented yes probability without a separate confidence field.

Shadow mode never edits PPO actions or allocations. Jev failure is distinguished
from a negative answer and cannot undo the already-committed PPO result. Each
attempt is stored in the additive `jev_evaluations` table, linked to its
`pipeline_runs` record. The run-detail endpoint includes its request payload,
structured response, judgments, verification summary, status, timestamps, and
failure details. `initialize_database()` creates the new table without
recreating existing tables or records.

Set `TYPESAFE_API_KEY` in the NUHI project-root `.env` (copied from
`.env.example`) or in the process environment. Never commit the key.
`TYPESAFE_TIMEOUT_SECONDS` configures the request timeout and defaults to 20.
The official request and response schema is documented at
<https://docs.typesafe.ai/api/system-one>.

Run the API tests from the project root:

```powershell
python -m unittest discover -s services/nuhi_api/tests -v
```

Set the key for the current PowerShell session and start the API:

```powershell
$secureKey = Read-Host 'TypeSafe API key' -AsSecureString
$keyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
$env:TYPESAFE_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPointer)
[Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPointer)
uvicorn app.main:app --app-dir services/nuhi_api --host 127.0.0.1 --port 8888
```

Check the local date range, then use an `origin_date` that has complete city
records and valid lag features. Jev is evaluated after the PPO decision and
database commit:

```powershell
$status = Invoke-RestMethod -Uri 'http://127.0.0.1:8888/api/v1/data/historical/status'
$status
$originDate = Read-Host 'Enter a valid historical observation date (YYYY-MM-DD)'
$body = @{ origin_date = $originDate } | ConvertTo-Json
Invoke-RestMethod -Method Post `
	-Uri 'http://127.0.0.1:8888/api/v1/pipeline/historical/daily' `
	-ContentType 'application/json' -Body $body
```

Inspect the saved Jev record at
`GET /api/v1/pipeline/runs/{database_run_id}`. The historical API data must
cover the requested origin date; no paid TypeSafe call is made by the test
suite.
