# Capstone Step 9: Deployment and Engineering Plan

What gets deployed: the **recall model** from Steps 7 and 8.  Tuned histogram gradient boosting, 11 features, < 1 MB, trained **only on public data** (Duolingo + MaiMemo review logs).  Input: a learner's review history for one item.  Output: P(recall) at the next review.  My learning system turns that into mastery per concept and a review list.

**Proposed deployment: local Docker on my laptop, because the data is sensitive.**  Nothing goes to the cloud by default.  $0.  If a public URL is ever needed (e.g. Step 12), only the public-data model goes to the cloud, never my vault data or ideas.

Deploying is not training.  The model is the small part.  The plan below covers packaging, serving, logging, monitoring, retraining and redeploying.

## Why local: the data is sensitive

**Local deployment is preferred because of the sensitive nature of the data.**  To score anything, the model needs a learner's full review history: what they know and don't know, what they get wrong, how often they forget, and timestamps that show when and how much they study.  In my own system it also touches my personal notes and concept graph.  That is personal learning data.  Sending it to a cloud API means it leaves my machine, sits in someone else's logs and storage, and needs access control, encryption and retention rules to stay safe.  Running locally avoids all of that: the data never leaves the laptop.  $0 cost is a bonus, not the main reason.

The cloud only ever sees the public datasets and the model trained on them.

## 1. What the deployment needs

| Need | Why | Number |
|---|---|---|
| **Privacy (main driver)** | Review histories and notes are sensitive.  They never leave my machine. | 0 private rows sent anywhere |
| No running cost | Personal project; no idle bills. | $0/month |
| Easy for a mentor to run | One command, web UI + API docs. | `docker compose up` |
| Fast enough for one review screen | Score all due items in one call. | ~3 ms per 1,000 predictions (Step 7) |
| Daily batch | Refresh mastery per concept and the learning maps. | Thousands of items: < 1 s |
| Heavy retrain, rarely | Full rebuild on 239M public rows. | ingest ~7 min, clean ~4 min, train 44 s, score 47.7M rows 3.5 min (Step 8) |
| Scale story | 1M learners x 100 reviews/day = 100M predictions/day. | ~1,200 predictions/s average |

## 2. Options considered

| Option | How | Cost | Speed to deploy | Performance | Monitoring / logging | Fit |
|---|---|---|---|---|---|---|
| A. Python library + CLI | `pip install`, `recall score <vault>`. | $0 | Fastest | Fine (in-process) | Own logs | Nightly batch, inside B |
| **B. Own API in Docker, on my laptop** | FastAPI + own Dockerfile, `docker compose up`. | $0 | Fast | ~ms per request | Own JSON logs + daily report | **Chosen** |
| C. Same image on serverless (AWS Lambda / Cloud Run) | Push image, public HTTPS URL, scale to zero. | ~$0–2/month at demo traffic | Fast | Cold starts of a few s | Cloud logs | Optional public demo, public-data model only |
| D. Managed endpoint (SageMaker / Vertex AI / Azure ML / watsonx) | Upload model, platform serves it. | Bills every hour, idle or not | Medium | Fine | Built-in model monitor | Rejected: cost, and private data would need the cloud |
| E. Kubernetes (own manifests) | Same image, Deployment + HPA. | Cluster cost even when idle | Slow | Scales best | Full control | Only for the 100M/day case |
| F. Obsidian plugin | Shows "review next" list and mastery colours. | $0 | Medium | Fine | Same as B | Possible front end on top of B, later |

**Decision: B (with A inside it), because the data is sensitive.**  Local is the only option where review histories never leave the machine.  I write the packaging, the API, the web UI and the container myself.  No pre-made model hosting.  It runs on my laptop with `docker compose up`.  The same image can go to a serverless platform (C) if a public URL is required, or to Kubernetes (E) at scale, without changes.

Retraining also runs locally, as a second container (`docker compose run train`).  If the laptop runs short of disk or RAM for the full rebuild, the same container runs on a rented machine for cents, on public data only.

## 3. Architecture

```mermaid
flowchart LR
    subgraph Sources["Public datasets (linked, never in git)"]
        R[Duolingo + MaiMemo<br/>Harvard Dataverse]
    end
    subgraph Laptop["My laptop: Docker, $0"]
        subgraph TrainC["train container (monthly or on trigger)"]
            R --> I[ingest<br/>scale_pipeline.py]
            I --> P[(data/ Parquet<br/>dated snapshots)]
            P --> F[clean + features<br/>DuckDB SQL]
            F --> T[train + tune<br/>scale_training.py]
            T --> E{gate vs<br/>current model}
            E -- better --> REG[(models/ registry<br/>versioned folders)]
            E -- worse --> X[keep current]
        end
        subgraph ApiC["recall-api container"]
            REG --> API[FastAPI: UI, /docs,<br/>/predict, /reviews]
            API --> LOG[(logs/ JSON lines)]
            API --> OUT[(outcomes.duckdb)]
        end
        V[(Obsidian vault)] --> B[nightly batch]
        B --> API
        B --> M[mastery per concept<br/>learning maps]
        U[browser, notebook,<br/>Postman, curl] --> API
        LOG --> MON[daily monitor job]
        OUT --> MON
        MON -- drift / worse --> TRIG[retrain trigger]
    end
    TRIG -.-> T
```

### How it fits the rest of the ML pipeline

| Stage | Step | Code | Deployed as |
|---|---|---|---|
| Data | 5, 8 | `scale_pipeline.py` | `train` container |
| Features | 5, 8 | DuckDB SQL + **one shared `features.py`** | same code in training and serving |
| Train + tune | 7, 8 | `recall_models.py`, `scale_training.py` | `train` container |
| Evaluate | 7, 8 | grouped split by learner, log loss / AUC / calibration | gate before release |
| Serve | 9 | `serve/app.py` (new) | `recall-api` container |
| Monitor | 9 | `monitor/` (new) | scheduled job |

**Biggest risk: training/serving skew.**  Features are built in SQL at training time.  At serving time they come from one request's history.  Fix: one Python feature function, used by both, plus a test that runs both paths on the same rows and checks they match.  Item lookups (`item_difficulty`, `item_recall_rate`) ship inside the model artifact.

## 4. Packaging

```
learning-system-capstone/
  src/recall/            # package: features.py, model.py, io.py
  serve/app.py           # FastAPI: UI, /docs, /health, /predict, /reviews
  serve/templates/       # simple web UI
  monitor/check.py       # drift + live quality
  pipelines/train.py     # Step 8 rebuild as one command
  notebooks/capstone_11_api_demo.ipynb
  docs/                  # Sphinx API docs
  Dockerfile
  docker-compose.yml     # services: recall-api, train
  tests/                 # unit, feature parity, API contract, edge cases
  .github/workflows/ci.yml
```

Data, models and logs live in mounted folders (`data/`, `models/`, `logs/`), git-ignored.

Model artifact = one folder per version:

```
models/recall-hgb/2026-12-16_a1b2c3/
  model.joblib            # fitted pipeline
  item_lookup.parquet     # item_difficulty, item_recall_rate (public items only)
  model_card.json         # data snapshot + checksum, git commit, params, test scores, feature ranges
  demo_examples.json      # a few public test-learner histories for the UI
models/current -> recall-hgb/2026-12-16_a1b2c3
```

Dockerfile sketch:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --frozen --no-dev
COPY src/ src/
COPY serve/ serve/
ENV MODEL_DIR=/models/current
USER 1000
HEALTHCHECK CMD curl -f http://localhost:8000/health || exit 1
CMD ["uv", "run", "uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

The model is **mounted**, not baked in.  New model = new folder + switch `current` + restart.  Same image.

## 5. Serving (pseudo code)

```python
app = FastAPI(title="Recall API")       # Swagger UI at /docs, OpenAPI at /openapi.json
model = load(MODEL_DIR)                 # joblib + item lookup + model card

@app.get("/")                           # web UI: pick a public demo learner or paste a history
def ui(): return render("index.html", examples=model.demo_examples)

@app.get("/health")
def health(): return {"status": "ok", "model_version": model.version}

@app.post("/predict")                   # read: score a review screen in one call
def predict(req: PredictRequest):       # pydantic: items[{item_id, history[{t, recalled}]}], now
    X = [features.from_history(i.history, i.item_id, req.now, model.items) for i in req.items]
    flags = validate_ranges(X, model.card)          # out-of-range -> clip + flag, never crash
    p = model.predict_proba(X)[:, 1]
    pid = new_id()
    log_json(pid, model.version, X, p, flags, latency())
    return {"prediction_id": pid, "model_version": model.version, "p_recall": p.round(4).tolist()}

@app.post("/reviews")                   # write: report what really happened
def report(r: ReviewOutcome):           # prediction_id, item index, recalled (0/1)
    outcomes.upsert(r)                  # DuckDB file, idempotent on (prediction_id, item)
    return {"stored": True}

def score_vault(vault_dir):             # nightly batch
    reviews = read_flashcard_reviews(vault_dir)
    p = model.predict_proba(features.from_reviews(reviews))
    write_mastery(concepts_from(p), vault_dir)       # feeds the learning maps
```

## 6. After deployment: monitoring

`/reviews` brings the real outcome after each prediction.  My own review results do this every day.  For demos, a replay script sends public test-learner reviews in time order.  So live quality is measured on real labels, not only drift.

| What | How | Alert when |
|---|---|---|
| Service health | `/health`, Docker healthcheck + restart, latency, error rate from logs | errors > 1%, p95 latency > 200 ms |
| Input drift | PSI per feature vs the training distribution in the model card | PSI > 0.2 on any feature |
| Prediction drift | mean P(recall) per day vs observed recall rate | gap > 5 points for 7 days |
| Live quality | join predictions to outcomes: rolling log loss, AUC, calibration | log loss > Step 8 test (0.486) + 0.02 for 2 weeks |
| Data quality | missing history, unknown items, out-of-range values | > 5% of requests |
| My data vs public data | separate report for vault reviews (cold start: no item stats) | calibration off by > 5 points |

Logging: one JSON line per request (request id, model version, features, prediction, flags, latency).  Kept 90 days.  A daily job (cron / launchd) builds a small report (CSV + chart) into the vault, next to the learning maps.

## 7. Retraining and redeploying

```mermaid
flowchart LR
    S[Trigger:<br/>monthly OR alert OR new features] --> RB[Rebuild data<br/>Step 8 pipeline]
    RB --> TR[Train challenger]
    TR --> G{Gate on held-out<br/>recent learners}
    G -- worse or not calibrated --> STOP[Keep champion<br/>log why]
    G -- better --> SH[Shadow: score live<br/>traffic, don't use]
    SH --> CMP{1 week: better on<br/>real outcomes?}
    CMP -- yes --> PROMOTE[Promote:<br/>switch 'current' link]
    CMP -- no --> STOP
    PROMOTE --> WATCH[Watch alerts]
    WATCH -- worse --> RB2[Roll back:<br/>point 'current' to previous]
```

Pseudo code:

```python
def retrain_and_release():
    data = build_dataset(sources=LINKED_PUBLIC_DATASETS)    # Step 8 pipeline
    challenger = fit(tuned_hgb(), sample(data.train, 4_000_000))
    champ = load("current")
    s_new, s_old = evaluate(challenger, data.recent_test), evaluate(champ, data.recent_test)
    if s_new.log_loss < s_old.log_loss - 0.001 and s_new.calibration_ok:
        save(challenger, version=today_gitsha())            # never overwrite
        run_shadow(challenger, days=7)
    else:
        log("kept champion", s_old, s_new)

def promote(version):
    relink("models/current", version)                       # atomic switch
    restart("recall-api")
def rollback():
    promote(previous_version())
```

Rules:
- Every model version is kept, with its model card.  Rollback is one command.
- Same grouped-by-learner split as Steps 7/8.  Test learners never trained on.
- Gate on log loss + calibration, not AUC alone (mastery needs honest probabilities).
- Learning curve was flat after ~4M rows, so a monthly rebuild is cheap.  Re-check when features change.
- For Step 11 the retrain is one manual command.  Scheduling it comes later.

## 8. CI/CD

| On | Runs |
|---|---|
| every push | lint, unit tests, feature parity, API contract + edge-case tests, build image |
| tag `model-*` | load artifact, smoke test `/predict` on fixed rows, compare to stored scores |
| tag `v*` | push image to GitHub container registry, so `docker compose up` pulls it |

Training data never goes into git or the image.  Datasets stay linked.

## 9. Costs and trade-offs

| Item | Cost | Trade-off |
|---|---|---|
| Local API + batch (Docker) | $0 | Only runs when my laptop is on.  Fine: I study on it.  Nobody else can reach it. |
| Local retrain | $0 | Full rebuild needs ~18 GB free disk and ~8 GB RAM for a while.  Monthly, so OK. |
| Fallback: same `train` container on a rented machine | cents per rebuild | Only if the laptop can't do it.  Public data only. |
| GitHub Actions + container registry | $0 | Free tier. |
| Serverless public demo (optional) | ~$0–2/month | Public URL; public-data model only. |
| Managed endpoint (rejected) | bills every hour | Costs while idle. |
| Kubernetes (rejected for now) | cluster cost | Only worth it at 100M predictions/day. |

At 100M reviews/day: batch scoring at ~230k rows/s on 4 CPUs is ~7 min a day.  Online traffic ~1,200 requests/s average: a few container replicas behind autoscaling.

## 10. Shortlist of next steps (Step 11)

1. **Package** `src/` as `recall`, with one shared `features.py` + feature parity test.
2. **Save the Step 8 model** as a versioned artifact with a model card and public demo examples.
3. **Build `serve/app.py`**: `/predict` (read), `/reviews` (write), `/health`, Swagger at `/docs`, simple web UI at `/`.
4. **Dockerfile + docker-compose** (`recall-api`, `train`).  Run locally.
5. **Logging + monitor job** (drift, live log loss, calibration) + a replay script with public test learners.
6. **Tests**: pytest contract + edge cases, a Postman collection against `localhost`.
7. **Docs**: Sphinx API docs from docstrings; README starts with install, build, `docker compose up` and how to use the app.
8. **Demo notebook** calling the API, blog-style.
9. **Retrain** as one command; promote + rollback scripts.  CI on GitHub Actions.
10. **Nightly batch** on my vault → mastery → learning maps.

To confirm with my mentor: is local Docker enough, or does Step 12's "deployed on a cloud platform" require the optional public demo (C)?
