# Spacing study, Dec 2026: how far apart must the LCPs be?

Question from the project lead (after the TKM meeting): how much must the distance between LCPs grow so they no longer clash at mid-day in Dec/Jan? Can we grow only X and keep Y?

- **One-page summary for the email (PDF):** [`LCP_spacing_summary.pdf`](LCP_spacing_summary.pdf)
- **Report (English):** [`REPORT.md`](REPORT.md)
- **Reply to the project lead (Slovenian):** [`odgovor_projektni_vodja.md`](odgovor_projektni_vodja.md)
- **Short email synopsis (English):** [`email_synopsis.md`](email_synopsis.md)

## Files

| File | What it does | Runtime |
|---|---|---|
| `spacing_study.py` | All clash scenarios (baseline, X = Y, X only, Y only, staggered rows, sensitivities). Writes `results/` | ~2 min |
| `validate_against_app.py` | Runs the desktop app's own `SimulationWorker` for 3 days × 5 cases and checks that the clash flags match `spacing_study.py` minute by minute | ~3 min |
| `shading_side_effect.py` | Annual self-shading loss per layout with the app's `ShadowEngine`. Infinite grid by default; `--fields` uses the real 4x4 fields with 2.30 / 2.40 m gaps | ~3 min / ~15 min |
| `make_figures.py` | Figures in `figures/` from `results/` (needs `matplotlib`) | ~10 s |
| `make_onepager.py` | One-page summary: `onepager.html` + `figures/onepager_layouts.svg`. Open the HTML in Chrome/Edge and print to PDF (A4, margins "None") to get `LCP_spacing_summary.pdf` | ~5 s |
| `results/summary.json` | All headline numbers | |
| `results/*.csv` | Daily clash tables, sweeps, trade-off table, shading, validation | |

The study scripts import the simulator's physics unchanged: `lcp/physics/kinematics.py` (`AzElRig`) and `lcp/physics/collisions.py` (`CollisionDetector`). No file outside this folder was modified.

## Running on Windows 11 (Python 3.12)

Open PowerShell in the repository folder (the folder that contains `run_desktop.py`).

1. Get this branch:

   ```powershell
   git fetch origin claude/happy-thompson-dkmjqg
   git checkout claude/happy-thompson-dkmjqg
   ```

2. Create a virtual environment and install the dependencies (once):

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install -r requirements.txt matplotlib
   ```

3. Start the desktop app. Always start it from the repository root, because the app finds `sun positions CSV\` and the DNI CSV relative to the current folder:

   ```powershell
   .venv\Scripts\python run_desktop.py
   ```

4. Re-run the study (optional):

   ```powershell
   .venv\Scripts\python studies\spacing_2026_12\spacing_study.py
   .venv\Scripts\python studies\spacing_2026_12\validate_against_app.py
   .venv\Scripts\python studies\spacing_2026_12\shading_side_effect.py
   .venv\Scripts\python studies\spacing_2026_12\shading_side_effect.py --fields
   .venv\Scripts\python studies\spacing_2026_12\make_figures.py
   ```

Calling `.venv\Scripts\python` directly avoids PowerShell's script-execution policy, which can block `Activate.ps1`. If you prefer to activate the environment, first run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then `.venv\Scripts\Activate.ps1`.

Tested here with Python 3.13, numpy 2.5, pandas 3.0, pvlib 0.16 and PyQt6. Nothing in the code needs a newer Python than 3.12.

## Reproducing a result in the GUI

1. **Geometry Config:** set Pitch X = Pitch Y = `2.15` and Clash Tolerance = `0.05` (or `2.22` / `0.10`).
2. **Simulation Settings:**
   - Set Start Date to any day in **2025**. Clashes-only mode centres on 21 Dec of the start year, and the sun CSVs cover Jul 2025 – Mar 2026; for other years the app falls back to pvlib.
   - Tick "Run Clashes Only".
   - Set Days +/- Solstice = `60`. With a 10 cm clearance the season runs 6 Oct – 7 Mar, so use about `80`.
   - Set Min Elevation = `65`. With a 10 cm clearance clashes start at 68° elevation, so the default of 70 would miss some.
   - Set Timestep = 1 min.
3. Press **RUN SIMULATION**. The Daily Analysis table shows zero clash steps at 2.15 m. Set the pitch back to 1.70 m to see the clashes return.

In CSV sun mode the app's time axis is UTC, so add 2 h for South African time (SAST). See REPORT.md, Appendix B.
