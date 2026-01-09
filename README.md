# NYC Subway Delay Risk - Step 1

This is Step 1 of the NYC Subway Delay Risk project, focusing on database infrastructure and connectivity setup.

## Prerequisites

- Docker and Docker Compose
- Python 3.8+
- Make (optional, for convenience commands)

## Setup

1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```

2. Start the database services:
   ```bash
   make up
   ```
   Or manually:
   ```bash
   docker-compose up -d
   ```

3. Verify database connectivity:
   ```bash
   make db-check
   ```
   Or manually:
   ```bash
   python scripts/db_check.py
   ```

## Database Access

### pgAdmin

Access pgAdmin at http://localhost:5050

- Email: `admin@local.dev` (from .env)
- Password: `admin` (from .env)

To connect to PostgreSQL from pgAdmin:
- Click "Add New Server"
- Name: `nyc_postgres`
- Connection tab:
  - Host: `postgres`
  - Port: `5432`
  - Username: `postgres`
  - Password: `postgres` (from .env)

### Direct Connection

- Host: `localhost`
- Port: `5432`
- Database: `nyc_delay_risk`
- Username: `postgres`
- Password: `postgres`

## Makefile Commands

- `make up` - Start Docker containers
- `make down` - Stop Docker containers
- `make logs` - View container logs
- `make db-check` - Verify database connectivity
- `make reset-db` - Reset database (removes volumes and restarts)

## Project Structure

```
nyc-subway-delay-risk/
├── docker/
│   └── postgres/
│       └── init/
│           └── 001_init.sql    # Database schema initialization
├── scripts/
│   └── db_check.py              # Database connectivity check
├── src/
│   └── nyc_delay_risk/
│       ├── __init__.py
│       ├── config.py            # Configuration and DSN generation
│       └── db.py                # Database connection utilities
├── .env.example                 # Environment variable template
├── .gitignore
├── docker-compose.yml           # Docker services configuration
├── Makefile                     # Development commands
├── requirements.txt             # Python dependencies
└── README.md
```

## Database Schema

The database is initialized with the `mta` schema containing:

- **ingest_runs**: Tracks data ingestion runs
- **raw_events**: Stores raw GTFS-RT feed events
- **station_minute_facts**: Aggregated time-bucketed statistics

See `docker/postgres/init/001_init.sql` for full schema details.

---

## Step 2: GTFS-RT Ingestion

### Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Ensure database is running:
   ```bash
   make up
   ```

3. Update `.env` with feed URLs (or use defaults from `.env.example`)

### Usage

#### One-time Ingestion

Run a single ingestion cycle:
```bash
python scripts/ingest_once.py
```

This will:
- Create an ingest run record
- Fetch all configured subway feeds and alerts feed
- Parse protobuf entities
- Insert events into `mta.raw_events`
- Print a summary with event counts

#### Continuous Ingestion

Run continuous ingestion loop:
```bash
python scripts/ingest_loop.py
```

This will repeatedly run ingestion cycles, sleeping `POLL_INTERVAL_SECONDS` (default 60) between runs. Press Ctrl+C to stop.

### Verify Data

Check that events were ingested:
```sql
SELECT COUNT(*) FROM mta.raw_events;
SELECT feed_type, COUNT(*) FROM mta.raw_events GROUP BY feed_type;
SELECT * FROM mta.ingest_runs ORDER BY started_at DESC LIMIT 5;
```

### Configuration

Environment variables in `.env`:
- `POLL_INTERVAL_SECONDS`: Seconds between ingestion cycles (default: 60)
- `SUBWAY_FEED_URLS`: Comma-separated list of subway feed URLs
- `ALERTS_FEED_URL`: Alerts feed URL

If not set, defaults are used (see `.env.example`).

---

## Step 3: Aggregation

### Overview

Aggregate raw events into time-bucketed facts stored in `mta.station_minute_facts`. Uses SQL-based aggregation for efficiency.

### Usage

Run aggregation for both 60-second and 300-second buckets:
```bash
python scripts/aggregate_facts.py
```

This will:
- Aggregate events from the last `WINDOW_MINUTES` (default 120 minutes)
- Create/update 60-second buckets using `date_trunc('minute', event_ts)`
- Create/update 300-second buckets using `date_bin('5 minutes', ...)`
- Count events by feed_type (alerts, trip_updates, vehicle_positions)
- Upsert into `mta.station_minute_facts` using ON CONFLICT

### Verify Aggregation

Check aggregated facts:
```sql
SELECT 
    bucket_start, 
    bucket_size_seconds, 
    line_id, 
    stop_id,
    alerts_count,
    trip_updates_count,
    vehicle_positions_count
FROM mta.station_minute_facts
ORDER BY bucket_start DESC
LIMIT 10;
```

### Configuration

Environment variable in `.env`:
- `WINDOW_MINUTES`: Time window in minutes to aggregate (default: 120)

The aggregation processes events from `now() - WINDOW_MINUTES` to `now()`.

---

## Step 4: Dataset Building

### Overview

Build a machine learning dataset from aggregated facts with engineered features and labels. Uses pandas for transparent, auditable feature engineering.

### Features

The dataset includes:

- **Current counts**: `alerts_count`, `trip_updates_count`, `vehicle_positions_count`
- **Time features**: `hour_of_day` (0-23), `day_of_week` (0-6, Monday=0) from UTC timestamps
- **Rolling sums** per (line_id, stop_id):
  - 15-minute windows: `alerts_sum_15m`, `trip_updates_sum_15m`, `vehicle_positions_sum_15m`
  - 60-minute windows: `alerts_sum_60m`, `trip_updates_sum_60m`, `vehicle_positions_sum_60m`

### Label

Binary label indicating "alert in next 15 minutes":
- For each (line_id, stop_id) group sorted by time
- Label = 1 if ANY row in (t, t+15min] has `alerts_count > 0`, else 0

### Usage

Build the dataset:
```bash
python scripts/build_dataset.py
```

This will:
- Load facts from `mta.station_minute_facts` (bucket_size_seconds=60 only)
- Filter out rows where both `line_id` and `stop_id` are NULL
- Build features (current counts, time features, rolling sums)
- Build labels (alert in next 15 minutes)
- Split chronologically: train (70%), val (15%), test (15%)
- Save to `data/train.parquet`, `data/val.parquet`, `data/test.parquet`
- Print summary with row counts and positive rates per split

### Output

The script creates three parquet files in the `data/` directory:
- `data/train.parquet` - Training set (first 70% by time)
- `data/val.parquet` - Validation set (next 15% by time)
- `data/test.parquet` - Test set (last 15% by time)

Each file contains the same feature columns and the `label` column.

---

## Step 5: Model Training

### Overview

Train and evaluate machine learning models to predict subway delay risk. Includes Logistic Regression baseline and LightGBM, with metrics logged to MLflow.

### Models

- **Logistic Regression**: Baseline model with balanced class weights
- **LightGBM**: Gradient boosting model with early stopping on validation set

### Usage

Train models:
```bash
python scripts/train.py
```

This will:
- Load train/val/test parquet files
- Prepare numeric features (exclude line_id, stop_id, bucket_start, label)
- Train Logistic Regression and LightGBM
- Evaluate on validation and test sets
- Log metrics to MLflow experiment "nyc_delay_risk"
- Save best model to `models/best_model.pkl` (based on validation F1 score)
- Save confusion matrix PNG for test set
- Save last metrics to `models/last_metrics.json`

### Metrics

Both models are evaluated on validation and test sets with:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

### Output

- `models/best_model.pkl` - Best model (highest validation F1)
- `models/last_metrics.json` - Latest metrics for both models
- `models/confusion_matrix.png` - Confusion matrix for test set
- MLflow experiment "nyc_delay_risk" - All training runs and metrics

The best model is selected based on validation F1 score and only replaced if a new model performs better.

---

## Step 6: FastAPI Serving

### Overview

Minimal FastAPI service that loads the trained model and provides predictions based on the latest station data. Features are computed online from the database to match training feature engineering.

### Endpoints

- **GET /health**: Health check
  ```bash
  curl http://localhost:8000/health
  ```
  Returns: `{"status":"ok"}`

- **POST /predict**: Get delay risk prediction
  ```bash
  curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"line_id": "A", "stop_id": "A12"}'
  ```
  Returns: `{"probability": 0.23, "label": 0, "features": {...}, "as_of": "2024-01-01T12:00:00Z"}`

### Features

The API computes features online from the latest `mta.station_minute_facts` data:
- Current counts: `alerts_count`, `trip_updates_count`, `vehicle_positions_count`
- Time features: `hour_of_day`, `day_of_week` from latest bucket_start UTC
- Rolling sums: 15-minute and 60-minute windows for each count type

Feature computation matches training exactly, ensuring consistent predictions.

### Docker Deployment

Start all services including API:
```bash
make up
```

Or start API service separately:
```bash
docker-compose up api
```

The API will be available at http://localhost:8000

### Configuration

The API service:
- Loads model from `models/best_model.pkl` (mounted as volume)
- Connects to PostgreSQL using environment variables from `.env`
- Returns 404 if no data found for the requested (line_id, stop_id)
- Computes features from latest `bucket_size_seconds=60` facts

### API Documentation

Interactive API documentation available at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

## Step 7: Streamlit Dashboard

### Overview

Clean Streamlit dashboard that queries the FastAPI prediction endpoint and displays top risky stops with filtering and refresh capabilities.

### Usage

Start the dashboard:
```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at http://localhost:8501

### Features

- **Top N Risky Stops**: Displays stops sorted by delay risk probability (descending)
- **Line Filter**: Filter results by subway line using the sidebar selectbox
- **Refresh Button**: Reload all predictions from the API
- **Summary Metrics**: Total stops tracked, stops with data, high risk count, average risk probability
- **Detailed Table**: Shows risk probability, alert status, current counts, and rolling sums

### Configuration

The dashboard tracks a hardcoded list of (line_id, stop_id) pairs defined in `dashboard/app.py`. 

To modify tracked stops, edit the `TRACKED_STOPS` list in the dashboard file.

The API URL defaults to `http://localhost:8000` and can be modified in the `API_URL` constant.

### Dashboard Layout

- **Sidebar**: Controls for refresh, line filter, and top N selector
- **Main Area**: Summary metrics and top risky stops table
- **Expandable Section**: View all predictions in a full table

---

## Step 8: Monitoring with Prometheus and Grafana

### Overview

Monitor API performance and health with Prometheus metrics collection and Grafana visualization. The FastAPI application is automatically instrumented to expose metrics.

### Services

- **Prometheus**: Metrics collection and storage (port 9090)
- **Grafana**: Visualization and dashboards (port 3000)

### Setup

Start all services including monitoring:
```bash
make up
```

Or start monitoring services separately:
```bash
docker-compose up prometheus grafana
```

### Access

- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000
  - Default username: `admin`
  - Default password: `admin`
  - (Can be configured via `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD` environment variables)

### Metrics

The FastAPI application automatically exposes metrics at `/metrics` endpoint:
- Request rate and latency
- HTTP status codes
- Error rates
- Request duration histograms

### Grafana Dashboard

A pre-configured dashboard is available showing:
- Request rate over time
- Request latency (p95)
- Error rate
- HTTP status code distribution

The dashboard is automatically provisioned when Grafana starts.

### Configuration

- **Prometheus**: Scrapes API metrics every 15 seconds from `api:8000/metrics`
- **Grafana**: Pre-configured with Prometheus as default datasource
- Metrics retention: Managed by Prometheus storage configuration

---

## Step 9: Drift Detection and Weekly Retraining

### Overview

Monitor data drift using Population Stability Index (PSI) and implement automated weekly retraining with model replacement only when performance improves sufficiently.

### Drift Detection

Generate a drift report comparing the last 24 hours against a 7-day baseline:

```bash
python scripts/drift_report.py
```

This will:
- Load facts from prior 7 days (baseline) and last 24 hours (recent)
- Compute rolling features for both periods
- Calculate PSI for each rolling feature:
  - `alerts_sum_15m`, `alerts_sum_60m`
  - `trip_updates_sum_15m`, `trip_updates_sum_60m`
  - `vehicle_positions_sum_15m`, `vehicle_positions_sum_60m`
- Save report to `data/drift_report.json`
- Print console summary with PSI values and interpretations

#### PSI Interpretation

- **PSI < 0.1**: No significant change (🟢)
- **0.1 ≤ PSI < 0.25**: Minor change (🟡)
- **PSI ≥ 0.25**: Significant change / drift (🔴)

The script exits with code 1 if significant drift is detected.

### Weekly Retraining

Run weekly retraining pipeline:

```bash
python scripts/retrain_weekly.py
```

This will:
1. **Rebuild dataset**: Regenerate train/val/test splits from latest data
2. **Retrain model**: Train new models and evaluate
3. **Compare performance**: Load previous and new test F1 scores
4. **Replace model**: Only if test F1 improves by >= 0.01

The script:
- Loads previous metrics from `models/last_metrics.json`
- Compares new test F1 with previous test F1
- Replaces `models/best_model.pkl` only if improvement >= 0.01
- Prints summary with comparison

### Configuration

- **Drift thresholds**: PSI < 0.1 (no change), 0.1-0.25 (minor), >= 0.25 (significant)
- **Retraining threshold**: Test F1 improvement must be >= 0.01 to replace model
- **Time windows**: Last 24h vs prior 7d baseline for drift detection
- **Rolling features**: Only rolling sum features are checked for drift

### Output

- **Drift report**: `data/drift_report.json` (git-ignored) with PSI values and statistics
- **Console summary**: Formatted summary with PSI values, interpretations, and statistics

### Automation

These scripts can be scheduled via cron or other job schedulers:
- **Drift detection**: Run daily to monitor data distribution changes
- **Weekly retraining**: Run weekly to keep model up-to-date with latest data

