# WaferGuard

A wafer-map vision model that finds defect patterns, and an investigation agent that traces a bad lot back to the most likely process chamber and drafts an 8D report for an engineer to approve.

> **Read this first.** The wafer maps are real (WM-811K). The fab context around them (routes, chamber telemetry, maintenance logs, root causes, SOP documents) is **synthetic**. The agent results show that it recovers evidence that was injected into the data. They say nothing about accuracy in a real fab.

## How it works

1. **Vision** (`WaferNetHybrid`): classifies 7 known patterns, reconstructs the map, estimates severity and flags unfamiliar patterns as `NOVEL` (reconstruction error plus Mahalanobis distance, with Benjamini-Hochberg control).
2. **Telemetry**: estimates clock skew between chambers, joins sensor data to process steps and builds rolling drift features.
3. **Agent** (LangGraph): observe, hypothesise, verify, re-evaluate (at most 4 loops), draft. It must try to refute hypotheses, never blames the inspection step, and cites the documents it used.
4. **API** (FastAPI): live progress over SSE, a triage web page, token-based approval and a hash-chained audit log.

No LLM key is needed. The default provider is rule-based; OpenAI, Anthropic and local (Ollama) providers are optional.

## Setup (Windows PowerShell)

Python 3.12 or newer. Developed and tested with Python 3.14 on a 4 GB, CPU-only laptop.

Download the two datasets into `data/raw/` (they are not in the repository):

- `LSWMD.pkl` (about 2 GB), from <https://huggingface.co/datasets/lslattery/wafer-defect-detection>
- `secom.zip`, from <https://archive.ics.uci.edu/dataset/179/secom>

Then, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
.\make.ps1 all
```

`all` runs data, features, train, index, eval and serve, then opens the server on <http://127.0.0.1:8000>. Training takes hours on a CPU. These steps have not been re-run on a clean machine.

To use the trained model that is already in `artifacts/models/`, skip training:

```powershell
foreach ($s in "data", "features", "index", "serve") { .\make.ps1 $s }
```

On Linux or macOS, use the matching `make` targets.

### Approving a dossier

Copy `.env.example` to `.env`, set `WG_APPROVAL_SECRET`, then issue a token:

```powershell
.\.venv\Scripts\python -m waferguard.cli token --case-id <CASE_ID> --engineer-id <YOUR_ID>
```

## Results

### Vision (test split: 25,644 wafers, lots not seen in training)

| Metric | Result | Target | Met |
|---|---|---|---|
| Macro-F1 | 0.826 | ≥ 0.85 | No |
| Donut recall | 0.99 | ≥ 0.85 | Yes |
| Scratch recall | 0.70 | ≥ 0.85 | No |
| False alarm rate (including `NOVEL` flags) | 1.8% | ≤ 2% | Yes |
| Zero-day AUROC (Near-full and Random held out) | 0.994 | ≥ 0.90 | Yes |
| Severity error (mean absolute, points) | 0.71 | ≤ 4 | Yes |
| Grad-CAM peak on a failing die (100 wafers, automated check) | 68% (99% within 4 px) | ≥ 85% | No |

Recall for the other classes: Center 0.84, Edge-Loc 0.66, Edge-Ring 0.94, Loc 0.70, none 0.99.

### Agent (54 synthetic cases)

| Metric | Result | Target | Met |
|---|---|---|---|
| Correct chamber ranked first | 63% | ≥ 80% | No |
| Correct chamber in top 3 | 100% | ≥ 95% | Yes |
| Dossiers that refute a hypothesis | 100% | 100% | Yes |
| Inspection step blamed | 0 | 0 | Yes |
| Valid citations | 100% | 100% | Yes |

54 cases rather than 60, because Scratch and Donut had too few injected events. About 6% of cases produced no dossier.

### Speed and resources

| Metric | Result | Target | Met |
|---|---|---|---|
| Vision, one wafer (P95) | 49 ms | < 30 ms | No |
| Chamber cohort query (P95) | 45 ms | < 400 ms | Yes |
| Document retrieval (P95) | 36 ms | < 150 ms | Yes |
| 20 concurrent investigations (P95) | 25 s | < 3 min | Yes |
| Polar features, 172,950 wafers | 143 s | < 2 min | No |
| Telemetry memory saving | 62% | ≥ 60% | Yes |

Retrieval quality on 50 templated queries over the synthetic documents: recall@3 0.88, precision@3 0.76.

### Ablations

`reports/experiments.json` holds 11 runs: a LightGBM baseline and 10 network variants (the plan called for at least 12). The network runs use 35% of the training data and 2 epochs, so compare them only with each other. Batch size changed from 128 to 64 partway through because of memory limits; `base_batch64` is the reference for the later runs.

## Known limitations

- **The `NOVEL` flag was changed after seeing test results.** Each wafer is now compared with validation wafers of its predicted class instead of all wafers. Calibration uses validation data only. The effect:

  | | Before | After |
  |---|---|---|
  | Held-out (zero-day) wafers flagged | 97% | 68% |
  | Known wafers wrongly flagged | 2.5% | 1.1% |
  | Share of flags that are wrong | 40% | 29% (the setting was 5%) |
  | Agent: correct chamber first | 54% | 63% |

  Zero-day AUROC is the same in both (0.994), because only the threshold changed.
- Rare classes (Scratch, Loc, Edge-Loc) are the weakest.
- The SOP documents are synthetic. No mentor-provided corpus was used.
- The LLM providers were not used in any reported result.
- Cases are held in memory, so they are lost when the server restarts.

## Development

```powershell
.\make.ps1 test    # 57 tests, 94% coverage at the last run
.\make.ps1 lint    # ruff and mypy --strict
```

## Layout

```
waferguard/   data, features, models, rag, agent, api, evaluation
configs/      training and agent settings
tests/        unit, property and integration tests
reports/      metrics, figures and example agent traces
docs/         architecture decision records
artifacts/    trained models and audit logs
```
