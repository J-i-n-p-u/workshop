# Window/Door Counting from Floor Plans (API Baseline Plan)

## Goal (what you're asking)
You have multiple floor plan images and you want to **count the number of windows and the number of doors per plan**, using a vision-capable LLM via API, and compare **OpenAI vs Anthropic**.

Constraints:
- Planning only (no scripts yet).
- Start with **API setup first** (keys, environment variables, minimal “hello world” call).

## Current workspace structure (what we found)
- `demo_data/drawing/`
  - `drawing1.png`
  - `drawing2.png`
  - `drawing3.png`
  - `drawing4.png`
  - `drawing5.png`
- `demo_data/ground_truth.xlsx` (expected counts; use for evaluation)

Notes from inspecting `drawing1.png`:
- The plan includes a **legend** with symbols for **Door** and **Window**. This is helpful: prompts can explicitly instruct the model to follow the legend.

## Step-by-step plan (3 phases)

### Phase 1 — Set up API access (do this first)
**Outcome**: You can successfully make a single vision request to *either* provider from your local machine, without hardcoding secrets.

- **1) Decide which providers you want enabled**
  - Option A: OpenAI only (fastest to start)
  - Option B: Anthropic only
  - Option C: Both (recommended for comparison)

- **2) Obtain API credentials**
  - **OpenAI**: create an API key in your OpenAI account dashboard.
  - **Anthropic**: create an API key in your Anthropic console.

- **3) Store credentials safely (don’t commit keys)**
  - Use environment variables in your shell session (or a local `.env` that is gitignored if you later turn this into a git repo).
  - Suggested environment variable names:
    - `OPENAI_API_KEY`
    - `ANTHROPIC_API_KEY`

- **4) Minimal connectivity checks (“hello world”)**
  - Make one text-only request to confirm auth works.
  - Then make one **image+text** request to confirm your environment supports vision inputs end-to-end.

- **5) Record the exact setup instruction you referenced**
  - I did not find any setup/README/instructions files in this workspace that mention API keys.
  - Paste the course/project instruction here so it’s preserved with this plan:

    **(Paste instruction here)**

### Phase 2 — Define the counting task contract (inputs → outputs)
**Outcome**: A provider-agnostic spec for what “count doors/windows” means, so results are comparable.

- **1) Plan IDs**
  - Use the filename stem as ID: `drawing1` … `drawing5`.

- **2) Counting rules (you must decide these)**
  - What counts as a **door**?
    - Hinged door swing symbol counts as 1 door?
    - Double doors count as 1 or 2?
    - Sliding doors included/excluded?
  - What counts as a **window**?
    - Window symbol per legend counts as 1 window?
    - Multi-panel windows: count as 1 opening or multiple?

- **3) Output schema (same for OpenAI + Anthropic)**
  - For each plan, produce:
    - `plan_id` (string)
    - `doors_count` (integer)
    - `windows_count` (integer)
    - `notes` (string; optional, only for ambiguity)

- **4) Ground truth alignment**
  - Ensure `ground_truth.xlsx` includes a column that maps cleanly to `plan_id`.
  - Decide your evaluation metric:
    - exact match rate for each count
    - mean absolute error (MAE) for doors/windows

### Phase 3 — Run baseline extraction, evaluate, and iterate
**Outcome**: A fair comparison between providers, and a path to improve accuracy.

- **1) Baseline run (no preprocessing)**
  - For each `drawing*.png`, send it to each provider with the same instructions and schema.
  - Run multiple trials per plan (e.g., 3–5) to measure consistency.

- **2) Score vs `ground_truth.xlsx`**
  - Join predictions by `plan_id`.
  - Compute per-plan and overall errors for doors/windows.

- **3) Debug failures + improve**
  - If errors are systematic:
    - tighten the prompt (explicitly “use legend; count only architectural doors/windows”)
    - try preprocessing (crop margins/legend, tile into quadrants and sum, increase contrast)
    - add lightweight QC fields (e.g., “most uncertain area”)

## Baseline evaluation report (completed)

### 1) What the problem was and what we did
**Problem**: Given floor plan images (`demo_data/drawing/drawing*.png`), we want to automatically **count doors and windows per plan** using a vision-capable model, then **evaluate against** `demo_data/ground_truth.xlsx` and visualize performance.

**What we did**:
- Ran baseline extraction with `count_windows_doors.py` (OpenAI vision → writes `outputs/predictions_*.csv`).
- Evaluated predictions vs ground truth with `baseline_eval.py`:
  - Computes metrics: MAE and exact-match rates
  - Writes per-plan evaluation table (`eval_rows.csv`)
  - Produces plots (scatter and bar charts) under `outputs/eval_<timestamp>/`

### 2) How to run the related scripts

#### Set up Python environment (recommended on macOS)
This repo uses a virtual environment because system Python may block global installs (PEP 668).

```bash
cd /Users/jinpucao/Desktop/Stanford/CEE329/workshop
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### A) Run the baseline (creates a new predictions CSV)
Requires `OPENAI_API_KEY` in your environment or `.env`.

```bash
source .venv/bin/activate
python count_windows_doors.py --input_dir demo_data/drawing --pattern "drawing*.png" --output_dir outputs
```

This writes files like:
- `outputs/predictions_<timestamp>.csv`
- `outputs/predictions_<timestamp>.jsonl`

#### B) Run the evaluation + visualization (uses latest predictions by default)

```bash
source .venv/bin/activate
python baseline_eval.py
```

To evaluate a specific predictions file:

```bash
source .venv/bin/activate
python baseline_eval.py --predictions_csv outputs/predictions_YYYYMMDDThhmmssZ.csv
```

Outputs go to a folder like `outputs/eval_<timestamp>/` and include:
- `metrics.json`
- `eval_rows.csv`
- `bars_doors_by_plan.png`, `bars_windows_by_plan.png`
- `bars_abs_error_by_plan.png`
- `scatter_doors_true_vs_pred.png`, `scatter_windows_true_vs_pred.png`

### 3) What our evaluation result is
The validated run in this workspace used:
- Predictions: `outputs/predictions_20260422T173625Z.csv`
- Eval outputs: `outputs/eval_20260422T174127Z/`

**Overall metrics (N=5 plans)**:
- Doors MAE: **0.6**
- Windows MAE: **0.8**
- Doors exact-match rate: **0.4**
- Windows exact-match rate: **0.4**
- Both (doors and windows) exact-match rate: **0.0**

### 4) Analysis
- The model is usually **close** (MAE < 1 for both doors and windows), but it rarely gets **both counts exactly right** on the same drawing (0% both-exact on this run).
- The bar plots (`bars_*_by_plan.png`) help you see which specific drawings drive the error (systematic over/under-counting).
- The scatter plots (`scatter_*_true_vs_pred.png`) show how well predictions track ground truth globally; points off the \(y=x\) line indicate bias or recurring miss patterns.

**Likely error sources** (common in floor plans):
- Symbol ambiguity between windows vs openings, or doors vs arcs that are not doors.
- Counting conventions (e.g., double doors/sliding doors) might differ from the ground truth rules.
- Small symbols / low contrast: the model may miss items unless you zoom/crop.

**Next improvements to try (still “baseline-friendly”)**:
- Add light preprocessing: increase contrast, crop margins, or split into tiles/quadrants and sum.
- Add multiple trials per plan and report mean/variance (stability).
- Tighten the prompt to explicitly reference the legend region (and explicitly “do not count legend examples”).

## Next actions (when you come back)
- **API setup**: confirm which provider(s) you’re enabling first and paste the setup instruction into Phase 1.5 above.
- **Counting rules**: write down door/window counting conventions (Phase 2.2).
- **Baseline run**: once you can make a single vision call, we’ll define the exact prompt + schema and proceed to evaluation.

