# LCP pivot spacing for clash-free tracking at Koster

Technical report, 3 December 2026
Simulator: LCP-Sim, branch `claude/happy-thompson-dkmjqg`, study folder `studies/spacing_2026_12/`

## 1. Answers

| Question | 5 cm clearance | 10 cm clearance |
|---|---|---|
| Minimum pivot spacing, X = Y | **2.144 m** (build 2.15 m) | **2.220 m** (build 2.22 m) |
| Increase over today's 1.70 m | **+44 cm, factor 1.26** | **+52 cm, factor 1.31** |
| Increase only X, keep Y = 1.70 m | **Not possible.** The N-S neighbours clash 53.5 h/yr on 83 days, whatever X is | Not possible (96.5 h/yr, 103 days) |
| Increase only X, keep Y = 1.70 m, shift every other row by X/2 | **X ≥ 2.612 m** (build 2.62 m), factor 1.54 | X ≥ 2.851 m (build 2.86 m), factor 1.68 |
| Gaps between 4x4 fields (2.30 / 2.40 m) | Already clash-free | Already clash-free |
| Area per LCP inside a field (today 2.89 m²) | 4.62 m² uniform (+60 %), 4.45 m² staggered (+54 %) | 4.93 m² (+71 %), 4.86 m² (+68 %) |

With zero clearance (panels just touching) the minimum is 2.070 m, factor 1.22.

**The physics in one line.** Near zenith the azimuth drive turns each almost-flat square panel through every angle. Two neighbours stay apart only when their pivots are at least one panel diagonal plus clearance apart:

&nbsp;&nbsp;&nbsp;&nbsp;p_min = √( 2·(W + c)² + (T + c)² ),&nbsp;&nbsp; W = 1.46 m, T = 0.15 m, c = clearance.

The sun at Koster reaches this worst case. The simulated minimum sits within 1 mm of the formula, so no smaller spacing survives the full season.

## 2. Inputs

The study uses the design values stored in the simulator, unchanged from last year.

| Item | Value | Source in code |
|---|---|---|
| Panel outline | 1.46 m × 1.46 m square | `lcp/gui/mainwindow.py` defaults |
| Panel slab thickness (clash body) | 0.15 m | same |
| Pivot behind the glass | 0.38 m | same (`pivot_offset` = 0.305 m to slab centre) |
| Pivot spacing inside a 4x4 field | 1.70 m (X) × 1.70 m (Y) | `lcp/core/config.py` |
| Pivot spacing across field boundaries | 2.30 m (X), 2.40 m (Y) | same |
| Grid orientation | rotated 5.35° clockwise from north (Y ≈ north, X ≈ east) | same |
| Tracker | azimuth-elevation, panel normal on the sun, lower limit 15° elevation | `lcp/physics/kinematics.py` |
| Clearance ("Clash Tolerance") | 0, **5 cm** (app default), 10 cm | |
| Site | Koster, 25.86° S, 26.90° E, SAST = UTC+2 | `lcp/core/solar.py` |
| Sun positions | project ephemeris CSV, Jul 2025 to Mar 2026, 1 min | `sun positions CSV/` |
| DNI (for weighting) | monthly average-day table, Wh/m² per hour | `Koster direct normal irradiance_Wh per square meter.csv` |

## 3. Method

**Physics.** The study imports two simulator classes without changes: `AzElRig` (panel orientation for a sun position) and `CollisionDetector` (box-to-box clash test with clearance). An Az-El tracker points the panel normal at the sun and keeps the panel edge on the elevation axis horizontal. Every panel in the field tracks the same way, so neighbours always have identical orientations. Two parallel boxes clash when, in the panel's own frame, the pivot offset **d** satisfies |dₓ| < W + c, |d_y| < W + c and |d_z| < T + c. The pivot depth cancels for parallel panels.

**Exact minimum, no trial and error.** Scaling the pivot offset by a factor k scales **d** by k. The smallest k that separates a pair at one instant is k = min_j (limit_j / |d_j|). The minimum spacing for the season is 1.70 m × (largest k over all instants and neighbours). Every reported minimum was then re-checked with the app's `CollisionDetector`: clash-free 0.5 mm above it, clashing 5 mm below it.

**Sun data.** Near noon in December the sun's azimuth changes by several degrees per minute, so the study interpolates the 1-minute ephemeris to 5-second steps. It interpolates the sun direction vector, which avoids azimuth wrap-around near zenith. That gives 514,504 sun positions above 60° elevation for the season. Below 60° no layout in this study can clash: at 1.70 m and 10 cm clearance the lowest possible clash elevation is 68.3°, and wider spacings push it higher.

**Layouts.** All pivot offsets that could clash (shorter than the cut-off distance) come from the lattice:

- rectangular: a₁ = (X, 0), a₂ = (0, Y)
- staggered: a₁ = (X, 0), a₂ = (X/2, Y)

**Validation against the app.** `validate_against_app.py` runs the desktop app's own simulation worker (the code behind *RUN SIMULATION*) headless. It covered 21 Nov, 21 Dec and 21 Jan, at 1.70 / 2.10 / 2.15 / 2.22 m spacing and 5 / 10 cm clearance. The app's per-minute clash flags and the study's matched in all 15 cases (0 mismatched minutes; `results/validation_vs_app.csv`).

## 4. Results

### 4.1 Today: 1.70 m × 1.70 m

| Clearance | Clash days | Season | Max clash time per day | Clash hours per year | Share of annual DNI in clash windows |
|---|---|---|---|---|---|
| 0 cm | 85 | 9 Nov to 1 Feb | 41 min | 31.6 h | 0.8 % |
| 5 cm | 115 | 25 Oct to 16 Feb | 70 min | 64.5 h | 1.7 % |
| 10 cm | 153 | 6 Oct to 7 Mar | 112 min | 121.0 h | 3.2 % |

On 101 of the 115 clash days (5 cm) the panels clash in two windows between 11:00 and 13:17 SAST. The first window opens while the sun stands in the north-east (azimuth 32° to 68°), the second while it stands in the north-west (302° to 338°). Examples: 21 Dec 11:46-12:04 and 12:15-12:26; 21 Jan 11:28-12:08 and 12:34-13:01.

![Sun path near zenith with clash windows](figures/fig2_sunpath_clash_windows.png)

Daily clash time peaks in late November and late January, with a dip at the solstice (Figure 3). On 21 Dec the sun passes 2.3° from zenith and crosses the critical azimuths faster than it does a month earlier or later.

**Overlap, and the remembered 15-20 cm.** With zero clearance, a panel corner reaches up to **26.2 cm** into its neighbour, measured perpendicular to the neighbour's edge. Every day from 22 Nov to 19 Jan exceeds 25 cm. Overlaps of 20 cm or less occur only at the start (9 to 19 Nov) and end (22 Jan to 1 Feb) of the season. The corner meets the neighbour diagonally, so clearing a 26 cm overlap takes 26 × √2 = **37 cm** more pivot distance. A 5 cm clearance adds 5 × √2 = 7 cm more, which gives the +44 cm.

### 4.2 Why the panels clash

![Why panels clash](figures/fig1_why_panels_clash.png)

Above about 75° sun elevation the panels lie nearly flat (tilt under 15°). The azimuth drive turns each panel to the sun's azimuth, and the square turns with it. When the panel edge sits at 45° to the line between two pivots, the corners point at each other. Each half-diagonal measures 1.03 m, together 2.06 m, which exceeds the 1.70 m spacing. Tilt separates neighbours only when their offset along the panel normal exceeds slab thickness plus clearance (0.20 m). For a neighbour at 45° to the tilt direction, 1.70 m away, that offset is 10 cm at 85° elevation and reaches 20 cm only near 80°, so the clashes cluster above 80°.

### 4.3 Option B: increase X and Y together

| Clearance | Minimum spacing | Factor | Increase | Formula √(2(W+c)²+(T+c)²) | Worst instant (SAST) |
|---|---|---|---|---|---|
| 0 cm | 2.070 m | 1.218 | +37.0 cm | 2.070 m | 2 Dec 11:43, sun az 50.2°, el 84.3° |
| 5 cm | **2.144 m** | **1.261** | **+44.4 cm** | 2.145 m | 16 Jan 11:58, sun az 50.6°, el 82.5° |
| 10 cm | **2.220 m** | **1.306** | **+52.0 cm** | 2.220 m | 21 Jan 11:54, sun az 50.7°, el 80.9° |

In every case the worst instant comes when the panel edge sits at 45.0° ± 0.4° to the grid. Within the model, the minimum spacing also protects a neighbour that points at a different azimuth, for example a lagging or stuck drive, as long as both panels are near horizontal: each panel stays inside the circle its corners sweep.

### 4.4 Options C and D: increase only one axis

![Clash hours vs spacing](figures/fig4_clash_hours_vs_spacing.png)

With Y fixed at 1.70 m, the E-W neighbour stops clashing at X ≥ 2.144 m. The N-S neighbour keeps clashing 53.5 h/yr on 83 days (5 cm clearance) for any X; the study swept X up to 3.0 m. The N-S clash depends on Y alone. The panel orientation that brings corners together (edge at 45° to the grid) points the corners along both grid axes at once, so both neighbours hit the critical geometry at the same sun azimuths. Increasing only Y fails the same way: the E-W neighbour keeps clashing 50.3 h/yr.

### 4.5 Option E: one axis, staggered rows

Keep rows 1.70 m apart in Y, widen X, and shift every other row by X/2. The nearest neighbours then sit on the diagonal (X/2, 1.70 m), and the same-row neighbour moves to X.

| Clearance | Minimum X | Factor on X | Distance to diagonal neighbour | Area per LCP |
|---|---|---|---|---|
| 0 cm | 2.360 m | 1.39 | 2.069 m | 4.01 m² |
| 5 cm | **2.612 m** | **1.54** | 2.144 m | 4.44 m² |
| 10 cm | **2.851 m** | **1.68** | 2.218 m | 4.85 m² |

The diagonal distance lands on the same 2.144 m / 2.218 m limit as option B. Staggering uses about 3.5 % less land per LCP than option B because the circles pack tighter (Figure 5). Whether shifted rows suit the foundations, rails and fibre routing is a question for TKM.

![Layout options](figures/fig5_layout_options.png)

### 4.6 Sensitivity

| Variation | Minimum uniform spacing (5 cm) |
|---|---|
| Base case (CSV ephemeris, 5 s) | 2.1443 m |
| CSV, 1-min steps | 2.1410 m (1-min steps miss the exact worst instant) |
| pvlib instead of the project ephemeris, 5 s | 2.1441 m |
| Grid rotation 0° / −5.35° / 15° / 45° | 2.1442 / 2.1442 / 2.1443 / 2.1441 m |

- **Grid rotation does not matter.** At high elevation the sun sweeps through every critical azimuth, whichever way the grid points.
- **Field gaps:** at 5 and 10 cm clearance, no pair of panels across a field boundary clashes, at either 1.70 m or the new inner spacing. The tightest cross-field pair keeps a 7 % (5 cm) or 3.5 % (10 cm) distance reserve.
- **Panel outline:** each extra centimetre of panel width adds 1.41 cm to p_min. If a frame or bracket made the outline 1.50 m, p_min (5 cm) would grow to 2.20 m.

### 4.7 Intermediate spacings

If the team accepts a shorter stow season instead of zero clashes (uniform X = Y):

| Spacing | Days (5 cm) | h/yr (5 cm) | Max min/day (5 cm) | Days (10 cm) | h/yr (10 cm) | Max min/day (10 cm) |
|---|---|---|---|---|---|---|
| 1.70 m | 115 | 64.5 | 70 | 153 | 121.0 | 112 |
| 1.80 m | 95 | 35.8 | 43 | 121 | 66.0 | 69 |
| 1.90 m | 83 | 19.8 | 26 | 103 | 37.7 | 42 |
| 2.00 m | 73 | 9.4 | 13 | 91 | 20.6 | 25 |
| 2.10 m | 65 | 2.4 | 4 | 81 | 9.2 | 12 |
| 2.15 m | 0 | 0 | 0 | 77 | 4.9 | 7 |
| 2.20 m | 0 | 0 | 0 | 73 | 1.2 | 2 |
| 2.25 m | 0 | 0 | 0 | 0 | 0 | 0 |

The number of clash days falls slowly. Even at 2.10 m the panels still clash on 65 days, for a few minutes each, so any spacing below p_min still needs a working stow strategy.

![Clash minutes per day](figures/fig3_clash_minutes_per_day.png)

### 4.8 Side effects: land, shading, stow losses

**Self-shading.** `shading_side_effect.py` runs the simulator's `ShadowEngine` over a full year at 10-20 min steps, weighting each step with the DNI table. It sums the loss over all 16 positions of a 4x4 field in an endless pattern of fields with 2.30 / 2.40 m gaps.

| Layout (real 4x4 fields, 2.30 / 2.40 m field gaps) | Area per LCP incl. field gaps | Annual shading loss (range over the 16 positions) |
|---|---|---|
| 1.70 m inside fields (today) | 3.47 m² | **16.2 %** (8.6 to 20.2 %) |
| 2.15 m inside fields | 4.84 m² (+40 %) | **6.6 %** (5.4 to 7.2 %) |
| 2.22 m inside fields | 5.07 m² (+46 %) | **5.8 %** (5.1 to 6.2 %) |

Going from 1.70 m to 2.15 m raises the direct-beam energy per LCP by (1 − 0.066) / (1 − 0.162) − 1 ≈ **+11 %**. On an endless uniform grid (no field gaps) the same comparison gives 20.2 % → 7.2 %; staggered 2.62 × 1.70 m gives 8.3 %.

**Stow losses.** Today 1.7 % of the annual DNI (5 cm clearance) arrives during clash windows. The app's checkerboard stow parks half the panels during a clash, which costs about 0.8 % of annual energy and depends on the stow control working every day of the season. A clash-free spacing removes both.

On these numbers the shading gain (about 11 % per LCP) outweighs the stow loss (about 1 %) as the energy argument for wider spacing. The cost side is land, cabling and fibre length.

## 5. Limits of the model: points to confirm with TKM

1. **Panel outline.** The model treats the LCP as a clean 1.46 m square slab, 0.15 m thick. Anything that sticks out past the square (frame, brackets, drive housing, cables, fibre bundle) enlarges the circle the panel sweeps around its azimuth axis. The rule: pivot spacing ≥ diameter of that circle + clearance. Ask TKM for the largest distance from the azimuth axis to any part of the moving assembly.
2. **Clearance budget.** The clearance has to absorb pivot placement tolerance, tracking error, wind deflection and thermal growth on both neighbours. A ±2 cm placement tolerance on each of two pivots uses 4 cm of a 5 cm clearance. Unless TKM can show their tolerances fit into 5 cm, use **10 cm (2.22 m)**.
3. **Identical tracking.** The study assumes both neighbours point at the sun. A neighbour at a very different tilt (stowed, faulted) falls outside this study; the simulator's mechanical failure analysis covers that case.
4. **Sun data.** The study uses the 2025/26 season. The solstice declination changes by hundredths of a degree from year to year, which moves p_min by well under a millimetre.
5. **Shading numbers.** Direct beam only, average-day DNI profile, interior of an endless pattern of 4x4 fields. Panels at the plant edge shade less.

## 6. Recommendation

1. **If the layout can change:** use a uniform spacing inside the 4x4 fields of **2.15 m (5 cm clearance)** or **2.22-2.25 m (10 cm clearance)**, and keep the 2.30 / 2.40 m field gaps. At 2.22 m the inner spacing nearly equals the field gaps; ask TKM whether one uniform grid would make construction simpler.
2. **If only one axis may change:** increasing X alone does not remove the clashes. Staggered rows with **X = 2.62 m (5 cm) or 2.86 m (10 cm)**, Y = 1.70 m and every other row shifted by X/2 removes them and uses slightly less land than option B.
3. **If the layout stays at 1.70 m:** the plant needs the clash-avoidance stow (the simulator's clash contour and stow strategy workflow) on about 115 days a year, for up to 70 minutes a day around noon.

## Appendix A: Reproducing the results

From the repository root (see `README.md` for Windows commands):

```text
python studies/spacing_2026_12/spacing_study.py          # all clash scenarios -> results/
python studies/spacing_2026_12/validate_against_app.py   # app vs study, minute by minute
python studies/spacing_2026_12/shading_side_effect.py    # shading, endless grids
python studies/spacing_2026_12/shading_side_effect.py --fields   # shading, real 4x4 fields
python studies/spacing_2026_12/make_figures.py           # figures/
```

| Output | Content |
|---|---|
| `results/summary.json` | All headline numbers, worst instants, sensitivities |
| `results/baseline_daily_c00cm.csv` / `c05cm` / `c10cm` | Clash minutes, windows, first/last clash per day at 1.70 m (0 cm file also has the max overlap per day) |
| `results/uniform_pitch_vs_clash_season.csv` | Table 4.7 incl. DNI share |
| `results/sweep_uniform_x_only_y_only.csv` | Figure 4 data, split by neighbour |
| `results/sweep_staggered_y_const.csv` | Option E sweep |
| `results/shading_annual.csv`, `results/shading_annual_field_layout.csv` | Section 4.8 |
| `results/validation_vs_app.csv` | App cross-check |

## Appendix B: Issues found in LCP-Sim (not fixed)

None of these affect the clash results above.

1. **Time base in CSV sun mode.** The GUI runner (`lcp/gui/runner.py`) builds timestamps without a time zone. The sun CSVs are in UTC, so in CSV mode the simulated day and every displayed time are UTC (SAST − 2 h). `get_dni()` reads the local-time DNI table at the same UTC hour, which shifts DNI two hours against the sun and skews yield results in CSV mode. In pvlib mode the same timestamps count as SAST, so the two modes disagree by 2 h. Outside Jul 2025 to Mar 2026 the app falls back to pvlib for missing months and switches time base with only a console warning.
2. **Plant rotation sign.** `SimulationRunner.run_year()` computes `sun_az + 5.35`, while the GUI runner computes `sun_az − 5.35`. The GUI does not call `run_year()`. For clashes the sign does not matter (mirror symmetry, 2.1442 vs 2.1443 m), but it matters for shading.
3. **Field gaps in the yield model.** The physics kernel assumes an endless 1.70 m grid; field spacing affects only the 3D view (as `analysis_report.md` describes). For interior panels the app therefore reports the endless-grid shading of about 20 %, while the real 4x4 field layout averages 16.2 %. The 8-neighbour shadow kernel itself holds up: including every panel within 8.1 m changes the endless-grid result from 20.1 % to 20.2 %.
4. **Stale test.** `lcp/core/override_check.py` calls `solve_timestep(..., stow_override=...)`, an argument the engine no longer accepts.
