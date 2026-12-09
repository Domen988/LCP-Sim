# Raising every other LCP does not remove the clashes

Technical note, 9 December 2026
Simulator: LCP-Sim, study folder `studies/z_offset_2026_12/` (follow-up to `studies/spacing_2026_12/`)

## 1. Answer

**The idea:** raise every other panel by 20 to 30 cm in a checkerboard pattern, so that near zenith the corners of a raised panel pass above its four lower neighbours.

**The result:** it does not work, and it makes the clashes worse.

| Lift of every other panel | Clash days per year | Clash hours per year | Longest clash time in a day | Season |
|---|---|---|---|---|
| none (today) | 115 | 64 | 70 min | 25 Oct to 16 Feb |
| 0.20 m | 184 | 163 | 125 min | 20 Sep to 22 Mar |
| 0.30 m | 213 | 208 | 150 min | 5 Sep to 5 Apr |
| 0.50 m | 211 | 257 | 191 min | 8 Aug to 4 May |

Pivot spacing 1.70 m, 5 cm clearance, panel depth 0.15 m as in the simulator.

- **Why:** the lift helps only while the panels lie flat. As soon as they tilt towards a sun that stands on the lower panel's side, the tilt cancels the lift, both panels lie in one plane again, and the corners meet as they do today.
- **What would work:** the pivots of two neighbours must be 2.14 m apart measured in 3D. At 1.70 m spacing that needs a lift of **1.31 m**. A lift of 0.30 m replaces about 2 cm of horizontal spacing.
- **New finding on spacing:** the 2.15 m from the spacing study assumes a panel depth of 0.15 m. If the tilting assembly is 0.30 m deep the minimum becomes 2.17 m, and at 0.45 m it becomes 2.20 m (section 5).

## 2. The idea and the depth assumption

In a checkerboard, every panel's N, S, E and W neighbours sit at the other height. Diagonal neighbours keep the same height; they are 2.40 m apart and never clash.

For this concept one input decides the result: the **depth of the tilting assembly**. That is everything that tilts with the panel, measured square to the glass, from the glass surface down to the lowest part that moves with it (frame, receivers and fibre couplers under the lenses, back structure). A raised panel has to clear its neighbour with all of that. The simulator models the panel as a slab 0.15 m deep. The pivot sits 0.38 m below the glass, so the real assembly may be deeper. This study runs 0.15 m, 0.30 m and 0.45 m, each with the full 1.46 m outline over its whole depth.

## 3. Why the lift fails

![Why tilt cancels the lift](figures/fig1_why_tilt_cancels_the_lift.png)

*View along the tilt axis, sun direction 45° off the line between the two pivots, lift 0.30 m. In this view the pivots are 1.20 m apart. They are another 1.20 m apart into the page, less than the 1.46 m panel width, so panels that overlap in this view really intersect.*

Two parallel panels clash when they overlap in their own plane and their separation along the panel normal is smaller than depth plus clearance (0.20 m here). That normal separation is

&nbsp;&nbsp;&nbsp;&nbsp;d_n = Δz · sin(h) + p · cos(h) · cos(φ)

with lift Δz, pivot spacing p, sun elevation h, and φ the angle between the horizontal direction to the sun and the direction from the lower to the raised panel.

- **Sun on the raised panel's side** (cos φ > 0): the two terms add. The pair is safe once the lift exceeds 0.20 m.
- **Sun on the lower panel's side** (cos φ < 0): the terms subtract. At tan(h) = p · |cos φ| / Δz the separation is zero. For a 0.30 m lift and the sun 45° off the line that happens at 76° elevation. The pivots then lie in one tilted plane, 1.73 m apart, and the two corners still need 2.14 m.

In the simulation, 100 % of the clash time between lifted neighbours occurs with the sun on the lower panel's side. In a checkerboard, half of all neighbour pairs are in that position at any moment.

**Why the clash time grows.** Today the panels are coplanar only near zenith, which the sun reaches for a short time on mid-summer days. A lift moves the coplanar condition to 55 to 86° elevation (0.30 m). The sun passes through those elevations at the critical azimuths on many more days, and its azimuth moves more slowly there, so each crossing lasts longer.

## 4. Results at 1.70 m spacing

![Clash hours vs lift](figures/fig2_clash_hours_vs_lift.png)

Clash time rises with the lift up to about 0.9 m and reaches zero only at 1.31 m (depth 0.15 m), 1.34 m (0.30 m) or 1.38 m (0.45 m).

![Clash minutes per day](figures/fig3_clash_minutes_per_day.png)

With a 0.30 m lift the mid-summer clashes nearly disappear (December: 8 h instead of 18 h), but October and February each collect more than 50 h. The share of annual DNI that falls into clash windows grows from 1.7 % today to 4.4 % (0.20 m) and 5.7 % (0.30 m).

**Variant: raise every other row and widen X to 2.15 m.** The E-W neighbours are then clear, but the N-S neighbours behave as above: 54 h/yr without lift, 133 h/yr with 0.20 m, 159 h/yr with 0.30 m, zero only from 1.31 m.

## 5. What would work, and what the depth changes

The simulation confirms one rule to within a few millimetres in every case tested:

&nbsp;&nbsp;&nbsp;&nbsp;**3D distance between neighbouring pivots ≥ d_safe = √( 2·(W + c)² + (T + c)² )**

with panel width W = 1.46 m, depth T and clearance c. Lift and horizontal spacing combine by Pythagoras: √(p² + Δz²) ≥ d_safe.

![Lift needed vs spacing](figures/fig4_lift_needed_vs_pitch.png)

| Pivot spacing (X = Y) | 1.70 m | 1.80 m | 1.90 m | 2.00 m | 2.10 m | 2.15 m |
|---|---|---|---|---|---|---|
| Lift needed, 5 cm clearance | 1.31 m | 1.17 m | 0.99 m | 0.78 m | 0.44 m | 0 |
| Lift needed, 10 cm clearance | 1.43 m | 1.30 m | 1.15 m | 0.96 m | 0.72 m | 0.55 m |

**Depth of the tilting assembly.** The depth changes today's clash statistics a lot and the required spacing a little:

| Depth | Today at 1.70 m (5 cm clearance) | With 0.30 m lift | Minimum spacing without lift, 5 cm / 10 cm clearance | Lift needed at 1.70 m, 5 cm / 10 cm |
|---|---|---|---|---|
| 0.15 m (simulator) | 115 days, 64 h/yr | 213 days, 208 h/yr | 2.144 m / 2.220 m | 1.31 m / 1.43 m |
| 0.30 m | 175 days, 148 h/yr | 275 days, 337 h/yr | 2.164 m / 2.242 m | 1.34 m / 1.46 m |
| 0.45 m | 239 days, 272 h/yr | 365 days, 523 h/yr | 2.193 m / 2.273 m | 1.38 m / 1.51 m |

This also updates the spacing study: its 2.15 m (5 cm) and 2.22 m (10 cm) hold for a 0.15 m deep assembly. For 0.30 m build 2.17 m / 2.25 m, for 0.45 m build 2.20 m / 2.28 m. The real depth is a number to get from TKM.

## 6. Side effect on shading (estimate)

Same method as the spacing study: the simulator's shadow model, direct beam only, real 4x4 fields with 2.30 / 2.40 m gaps, 1.70 m spacing.

| Lift | Plant average shading loss | Lower panels | Raised panels |
|---|---|---|---|
| none | 16.2 % | 16.2 % | 16.2 % |
| 0.20 m | 16.4 % | 20.8 % | 11.9 % |
| 0.30 m | 16.6 % | 23.2 % | 10.0 % |
| 0.50 m | 17.5 % | 28.2 % | 6.8 % |

The plant average hardly moves, but the light is no longer shared evenly: with a 0.30 m lift a lower panel collects about 15 % less direct light than a raised one.

## 7. Putting the lift into the simulator (not done)

The clash test needs no change: `CollisionDetector` already works on the 3D offset between pivots. To make the lift a setting in the app:

1. `lcp/core/config.py`: add `checker_dz: float = 0.0` to `ScenarioConfig`.
2. `lcp/physics/engine.py`, `InfiniteKernel.__init__`: set pivot z to `checker_dz * ((r + c) % 2)`, and build the shading neighbour offsets from pivot differences so they carry the height.
3. `lcp/gui/runner.py`: the worker rebuilds the pivots after a config change; apply the same z there.
4. `lcp/gui/viewport.py` and `lcp/gui/sidebar.py`: draw panels at their height and add the input field.

The validation in this study already ran the app's 3x3 kernel with pivots lifted this way; its clash flags match the study sample for sample.

## 8. Method and reproduction

- Physics: LCP-Sim's `AzElRig` and parallel-box clash test, unchanged; all panels track identically.
- Sun: whole year and all elevations, because a lift moves clashes to lower sun. Project ephemeris Jul 2025 to Mar 2026 plus pvlib for Apr to Jun 2026; 5 s steps above 60° elevation, 1 min below (733,856 samples).
- Checks: the no-lift case reproduces the spacing study (115 days, 64.5 h/yr, 2.144 m). The study's clash flags equal `CollisionDetector` and the app's 3x3 kernel with lifted pivots in 8 cases, 0 mismatching samples (`results/validation_vs_app.csv`).
- Limits: rigid box with the full outline over its depth (conservative if the back structure is narrower than the glass); no tracking errors, tolerances or wind deflection; shading is direct beam only.

```text
python studies/z_offset_2026_12/z_offset_study.py            # clash scenarios, ~5 min
python studies/z_offset_2026_12/z_offset_study.py --shading  # shading estimate, ~5 min
python studies/z_offset_2026_12/make_figures.py
```

Interactive check for colleagues: `LCP_clash_simulator.html` is a single offline file with the same clash rule (3D view, sky map of clash positions, year totals). Open it in any browser.

Outputs: `results/summary.json`, `results/sweep_dz_checkerboard.csv` (all lifts, depths, clearances), `results/daily_clash_minutes_dz.csv`, `results/min_lift_vs_pitch.csv`, `results/sweep_dz_rows_x215.csv`, `results/shading_vs_dz.csv`.
