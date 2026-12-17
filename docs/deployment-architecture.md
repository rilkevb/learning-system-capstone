# Capstone Step 10: Deployment Architecture

Recall model for my learning system.  In: a learner's review history for one item.  Out: P(recall) at the next review.  The system turns that into mastery per concept and a "review next" list.  Model: tuned HistGradientBoosting from Step 8, 11 features, < 1 MB, trained on public data only.  Test log loss 0.486, AUC 0.715 on 47.7M unseen reviews.

**Chosen: local Docker on my laptop, because the data is sensitive.**  Nothing goes to the cloud by default.  $0.  An optional public demo (same image, public-data model only) is there if Step 12 needs a cloud URL.

Builds on the Step 9 plan ([deployment-plan.md](deployment-plan.md)).

![Deployment architecture (chosen)](figures/architecture.png)

## Why local: the data is sensitive

**Local deployment is preferred because of the sensitive nature of the data.**  To score anything, the model needs a learner's full review history: what they know and don't know, what they get wrong, how often they forget, and timestamps that show when and how much they study.  In my own system it also touches my personal notes and concept graph.  That is personal learning data.  Sending it to a cloud API means it leaves my machine, sits in someone else's logs and storage, and needs access control, encryption and retention rules to stay safe.  Running locally avoids all of that: the data never leaves the laptop.  $0 cost is a bonus, not the main reason.

The cloud only ever sees the public datasets and the model trained on them.

## 1. Components, inputs and outputs

Two containers under `docker compose`.  **train**: heavy, rare, public data.  **recall-api**: light, always on while I study.  Data, models and logs in mounted folders.

| Component | Input | Output | Runs |
|---|---|---|---|
| Ingest | Duolingo + MaiMemo files (linked, streamed over HTTPS) | raw Parquet in `data/` | `train` container |
| Clean + features | raw Parquet | feature Parquet (DuckDB SQL + shared `features.py`) | `train` container |
| Train + gate | feature Parquet | challenger model + scores | `train` container |
| Model registry | passed model | versioned folder in `models/` + `current` link | local folder |
| recall-api | `POST /predict`: items + histories.  `POST /reviews`: real outcome.  `GET /`: web UI.  `/docs`: Swagger | P(recall) per item + prediction id + model version | `recall-api` container, localhost:8000 |
| Outcome store | `/reviews` calls | outcome rows | `outcomes.duckdb` |
| Nightly batch | my vault's review log | mastery per concept, learning maps | laptop (cron / launchd) |
| Monitor | logs + outcomes | daily report, retrain trigger | laptop, daily |
| Replay script | public test learners, in time order | `/predict` then `/reviews` calls | laptop or CI |

## 2. Where data lives and how it moves

- **Public data:** never copied into git.  Streamed from the source into `data/` as Parquet, one dated snapshot per rebuild.  Keep the last 2.  Checksums in the model card.
- **Model artifacts:** `models/`, one immutable folder per version: `model.joblib`, `item_lookup.parquet`, `model_card.json` (data snapshot + checksum, git commit, params, test scores, feature ranges), `demo_examples.json` (public test learners for the UI).
- **Requests and outcomes:** one JSON log line per request in `logs/` (90 days).  Outcomes in a DuckDB file, keyed by prediction id + item, so repeats are idempotent.
- **My vault data:** markdown in the vault.  Never leaves the laptop.  Not used to train the model.
- **Moves:** Parquet files between batch stages.  HTTP JSON between clients and the API on localhost.  Model folder mounted read-only into the API container.  Image from GitHub Actions to the GitHub container registry, pulled by `docker compose`.

## 3. Model lifecycle

- **When to retrain:** monthly, or earlier when the monitor fires: live log loss > 0.506 (test + 0.02) for 2 weeks, any feature PSI > 0.2, or a new feature set.  The Step 8 learning curve is flat after ~4M rows, so more data alone is not a reason.
- **Data for retraining:** latest snapshot of the public datasets (+ Anki once its login is set up).  Same cleaning SQL, same learner-grouped split.  Test = the most recent learners, never trained on.
- **Good enough to deploy:** challenger beats the champion on the same test set (log loss lower by ≥ 0.001), calibration error ≤ 0.03 per app, no app worse.  Then 1 week **shadow**: both models score, only the champion is used, compared on real outcomes.
- **Deploy:** the API loads `models/current`.  Promote = switch that link to the new version + restart the container (seconds).  Rollback = point it back.  One command each.
- **Stored as:** the versioned folder above.  Never overwritten.  Tag = date + git sha.

## 4. Monitoring and debugging

- **Health:** `/health` returns the model version.  Docker healthcheck restarts the container on failure.
- **Logs:** one JSON line per request: request id, model version, features, prediction, flags, latency.  Any bad prediction can be **replayed** with the same model version and the logged features.
- **Live quality:** `/reviews` brings real labels: my own reviews daily, the replay script for demos.  Daily: rolling log loss, AUC, calibration vs Step 8.  Input drift (PSI), prediction drift, error rate, p95 latency.  Report goes into the vault.
- **Debug path:** alert → report shows which feature or app moved → replay logged requests → compare with the previous model version → roll back if needed.

## 5. Errors and outages

| Failure | Response |
|---|---|
| API down / Docker not running | Nightly batch keeps its last scores; learning maps show those, then plain due dates.  Studying never blocks. |
| Model file missing or corrupt | Checksum fails on load → stay on the previous version, log an error. |
| Bad input (missing history, unknown item) | Unknown item → `difficulty_missing=1`, global item priors.  Invalid JSON → 422 with a clear message, logged. |
| Out-of-range features (e.g. 5-year gap) | Clip to training range, flag in the response and the log. |
| Too-large request | Max items per request → 413 with a clear message. |
| Retrain interrupted or laptop short of disk | Each stage writes Parquet, so the job resumes at the last finished stage.  Disk checked before starting (~18 GB needed). |
| Source dataset moved or changed | Pinned DOI + checksum.  Mismatch stops the rebuild.  Old snapshot still in `data/`. |
| New model worse in real use | Monitor catches it within days → one-command rollback. |

## 6. Tools and why

| Area | Tool | Why |
|---|---|---|
| Data | Arrow, Parquet, DuckDB | Proved in Step 8: 239M rows on one machine, ~3 GB RAM.  SQL ports to Spark later. |
| Model | scikit-learn HistGradientBoosting, joblib | Best model in Steps 7/8.  Small, fast, no GPU. |
| Serving | FastAPI, pydantic, Uvicorn | Typed input checks, Swagger docs for free. |
| UI | FastAPI + Jinja template | One simple form page; no separate front end. |
| Packaging | uv, Docker, docker-compose | One command to run.  Same image works serverless or on Kubernetes later. |
| Storage | local folders, DuckDB file | $0, nothing to host. |
| CI/CD | GitHub Actions + GitHub container registry | Tests, feature parity, API contract, image build.  Free tier. |
| Testing + docs | pytest, Postman collection, Sphinx | Contract + edge cases; API docs from docstrings. |
| Monitoring | JSON logs + DuckDB report, Evidently for drift | Enough for one user.  Prometheus + Grafana at scale. |

**Not chosen:** a cloud deployment by default: sensitive review histories would leave the laptop, and it costs money for no gain while I'm the only user.  A managed endpoint (SageMaker etc.) also bills every hour while idle.

## 7. Three architectures for three scenarios

| | A. Local Docker (chosen) | B. Public demo / a class, ~1k learners | C. 1M learners, 100M reviews/day |
|---|---|---|---|
| Serving | `docker compose` on my laptop | same image on serverless (Lambda / Cloud Run), public-data model only | Kubernetes/ECS, min 3 pods, 2+ zones, autoscale on CPU + p95 |
| Learner state | sent in the request | sent in the request / small DB | online feature store (Redis), request carries ids only |
| Outcomes | DuckDB file | managed key-value store | stream (Kafka/Kinesis) → object storage hourly |
| Rebuild | `train` container on the laptop | same, or a rented machine | Spark SQL nightly (same SQL) |
| Release | switch `current` link | new revision, traffic split | canary 5% → 100% |
| Cost | $0 | ~$0–30/month | ~$0.5k–1.5k/month |

![Scenario C architecture](figures/architecture_scale.png)

**Stress and edge cases.**  Morning study peaks (~5x average, ~6k requests/s in C): autoscaling + a warm minimum; each request scores a whole review screen in one batch.  Cold start for new learners or items: global priors, `difficulty_missing` flag.  Duplicate outcome reports: idempotent on prediction id + item.  Clock and time zone issues: gaps from UTC timestamps.  Latency: batch prediction is ~3 ms per 1,000 items, so overhead dominates; target p95 < 50 ms locally, < 200 ms in C.

## 8. Cost estimate

| Item | Scenario A |
|---|---|
| API + batch in Docker on my laptop | $0 |
| Retrain in Docker on my laptop (monthly, ~20 min, ~18 GB scratch disk) | $0 |
| GitHub Actions + container registry | $0 (free tier) |
| **Total A** | **$0/month** |
| Fallback: rented machine for one rebuild | cents, only if needed |
| B (optional public demo) | ~$0–2/month at demo traffic; ~$10–30/month for a class |
| C | ~$0.5k–1.5k/month (rough; load test first) |

**Time for Step 11 (15–20 h budget):** package + shared features + parity test ~3 h.  API + UI ~4 h.  Docker + compose ~2 h.  Logging + monitor + replay ~3 h.  Tests + Postman ~2 h.  Sphinx + README + demo notebook ~3 h.  Retrain command, promote/rollback, CI ~2 h.

## 9. Pre-deployment checklist

Questions from the Step 10 brief, each answered above.

**Design**

- [x] Major components, inputs and outputs (§1)
- [x] Where data is stored, how it moves (§2)
- [x] Retrain frequency and triggers (§3)
- [x] Retraining data, storage and management (§2, §3)
- [x] How a retrained model is evaluated, deployed, stored (§3)
- [x] Monitoring and debugging (§4)
- [x] Errors and outages (§5)
- [x] Tools (§6), cost and time (§8)

**Before go-live**

- [ ] `src/` packaged; one shared `features.py`; parity test passes (SQL vs Python on the same rows)
- [ ] Step 8 model saved as a versioned artifact with model card + checksum + public demo examples
- [ ] API contract + edge-case tests pass (pytest + Postman), read and write
- [ ] Load test: p95 latency and requests/s recorded
- [ ] Fallback tested: stop the API, learning maps still show the last scores
- [ ] Promote + rollback tested end to end
- [ ] Interrupted rebuild resumes; disk check works
- [ ] Logs contain no item text or personal notes; vault data never leaves the laptop
- [ ] No secrets in git or the image
- [ ] Monitor thresholds set and one alert fired on purpose
- [ ] README: install, build, `docker compose up`, how to call the API; Sphinx docs; demo notebook
- [ ] Ask mentor: is local enough, or does Step 12 need the public demo (B)?
