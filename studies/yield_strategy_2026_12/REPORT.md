# Clash avoidance by moving the panels

Check of the existing strategies, a verified algorithm, and what it costs

Technical report, 10 December 2026
Simulator: LCP-Sim, study folder `studies/yield_strategy_2026_12/`

> Follow-up: the all-panel manoeuvre (ALL) was dropped after this report and the drives turned out to be
> faster than 5 deg/min. [`CHECKERBOARD.md`](CHECKERBOARD.md) gives the smallest drive speed for the
> checkerboard strategy alone and the controller implementation. The numbers below are for 5 deg/min.

## 1. Answer

**The layout stays at 1.70 m, so the panels have to get out of each other's way around noon.** This study checked the two strategies that exist in the desktop app, built a new planner, and verified its output second by second.

1. **Lowering the elevation of one half of the checkerboard does not work.** With the "Clash Contour" table applied to half of the panels, the app's own conflict check reports 1,097 conflict minutes in December alone, on 31 of 31 days; 828 of those minutes are physical contact. Over the season the dipped and the tracking panels touch on 82 of 113 days, for 24.8 hours in total.
2. **The reason is geometric.** A panel that only lowers its elevation keeps the azimuth of its tracking neighbour. At the edges of the critical azimuth range the two panels sit side by side along the tilt axis, and tilting about that axis cannot move them apart. A yielding panel must also turn in azimuth, against the rotation of its neighbours.
3. **Two manoeuvres work, and the planner picks the cheaper one each day.**
   - **ALL:** every panel lowers its elevation together while the azimuth keeps tracking. Parallel panels at about 70° elevation cannot clash. Works on every day.
   - **HALF:** one half keeps tracking; the other half lowers to about 50 to 60° and turns its azimuth the opposite way. Half of the plant keeps producing, but the move is long, and with 5°/min motors it is impossible on 43 of the 125 days.
4. **Verified:** for every day of the season the planned motion was simulated at 1 s steps with rate-limited motors and tested in 27 cases (nominal, ±30 s timing error, ±0.5° pointing error, and both combined). Result: 0 seconds closer than 5 cm.
5. **Cost:** ALL loses 2.95 % of the plant's annual direct-beam energy; the per-day choice between ALL and HALF loses 2.54 %. The theoretical minimum is 1.69 %.

| Strategy (panel depth 0.15 m, clearance 5 cm, motors 5°/min) | Panels off the sun | Annual direct-beam energy lost | Closer than 5 cm | Physical contact |
|---|---|---|---|---|
| No avoidance, tracking only | none | none | 64 h on 115 days | 32 h on 85 days |
| App: Clash Contour on half of the panels | half, 72 h | 0.95 % | 64 h on 113 days | 24.8 h on 82 days |
| App: Clash Contour on all panels | all, 72 h | 1.90 % | 3.7 h on 113 days | 51 s on 6 days |
| App: Counter-Rotation on half of the panels | half, 171 h | 2.27 % | 31.6 h on 107 days | 8.3 h on 86 days |
| **This study: ALL** | all, 112 h | **2.95 %** | **0** | **0** |
| **This study: ALL or HALF, chosen per day** | mixed | **2.54 %** | **0** | **0** |
| Minimum: all panels off exactly while they would clash | all, 64 h | 1.69 % | | |

The three app strategies were generated with the GUI defaults and run through the same simulator and checker as the new plans.

**What decides the cost is not yet known:** the real motor speed, the real depth of the tilting assembly and the clearance. With a 0.30 m deep assembly the loss of ALL rises to 6.8 % (section 8).

## 2. Assumptions

| Item | Value |
|---|---|
| Panel | 1.46 × 1.46 m, depth 0.15 m, pivot 0.38 m below the glass |
| Layout | pivots 1.70 m apart, checkerboard of two groups, grid 5.35° from north |
| Clearance | 5 cm between any two panels |
| Motors | 5°/min on each axis (app default), elevation 15 to 90°, no acceleration limit |
| Controller | one table row per minute, linear interpolation between rows |
| Pointing tolerance | a panel collects light within 0.81° of the sun (app threshold) |
| Planning margins | motion planned at 4°/min; ±30 s timing error between neighbours; ±0.5° pointing error on either panel |
| Sun | project ephemeris, Jul 2025 to Mar 2026, 1 min, interpolated to 1 s |
| Energy | the app's DNI table; "loss" = share of the plant's annual direct-beam energy (2,285 kWh/m²) |

## 3. Why lowering the elevation of one half cannot work

![Safe poses of a yielding panel](figures/fig1_safe_poses.png)

*Each panel shows every pose a yielding panel could take (azimuth across, elevation up) while its four tracking neighbours point at a sun 86° high. White: at least 5 cm from all four neighbours. The dot is the tracking pose. The orange line is "lower the elevation only".*

- With the neighbours at azimuth 28° or 36°, the orange line never reaches a safe pose. No elevation helps.
- A safe pocket exists, but it lies at a different azimuth: near 63° when the neighbours are at 28°, near 54° at 36°, near 46° at 45°. As the trackers turn one way, the pocket moves the other way. The yielding panel has to counter-rotate, like one of two meshing gears, at an elevation below about 60°.
- No single pose is safe against every tracker orientation in the critical range; the study tested all of them. A yielding panel therefore cannot park; it has to move in step with its neighbours.

Two parallel panels behave differently: they clear each other as soon as their tilt is large enough. This is the basis of the ALL manoeuvre.

## 4. The two manoeuvres

![Two example days](figures/fig2_day_examples.png)

**ALL (left).** Every panel follows the sun's azimuth and holds a common elevation of about 70° through each critical window, then returns. One axis moves, all panels receive the same command, and no checkerboard is needed. All panels are off the sun for the window plus two short ramps.

**HALF (right).** The tracking half is untouched. The yielding half lowers its elevation and holds or reverses its azimuth while the trackers sweep past, then catches up. It is off the sun for 37 minutes on a median day at the edges of the season and for up to 116 minutes around the solstice.

HALF is cheaper on days when the sun stays below about 83°; there it halves the loss (15 November: 0.50 against 1.02 kWh/m²). Between 83° and 87° it runs into the motors: between the morning window and the afternoon window the yielding panels must swing by about 120°, and on 21 January they have 25 minutes for it. At 4°/min that is not possible. Around the solstice a path exists again, but the yielding half then stays away for the whole midday.

## 5. The algorithm

```text
INPUT   geometry, clearance, motor speed, margins, sun ephemeris (1 min)

ONCE PER GEOMETRY
  safety map U[azT, elT, azY, elY]: is a panel at (azY, elY) closer than the clearance to a
      neighbour at (azT, elT)?  Exact box test, 1 deg grid, 4 neighbour directions.
  grow the unsafe set by 1 deg in every dimension          (pointing margin)

FOR EACH DAY
  1. tracker path T(t): the sun, limited to the motor speed
  2. event = any time at which a panel that simply tracks is unsafe against a neighbour
             that is up to 30 s early or late                (timing margin)
     no event -> everybody tracks all day
  3. plan ALL : shortest path over the common elevation (1 deg steps) plus the state TRACK
     plan HALF: shortest path over yielder poses (azimuth x elevation, 1 deg) plus TRACK
        - knots every minute, straight moves, at most 4 deg/min per axis
        - every move checked every 6 s against U for all timing shifts
        - cost = minutes not in TRACK
  4. simulate both plans at 1 s with 5 deg/min motors; test 27 error cases with the exact box test
  5. keep the plans that pass; choose the one that loses less energy
OUTPUT  one row per minute for both checkerboard groups: azimuth, elevation, mode
```

The search in step 3 is a dynamic programme, so each plan is the shortest possible off-sun time for the given grid, speed and margins. A day takes 0.3 to 0.6 s to plan.

## 6. Verification

| Test | Result |
|---|---|
| Fast clash test against the app's `CollisionDetector` (non-parallel path), 100,000 random pairs | 0 mismatches |
| Fast clash test against an independent method (linear-programme feasibility), 4,000 pairs | 0 mismatches |
| Parallel limit against the rule of the spacing study, 20,000 cases | 0 mismatches |
| Safety map against the direct test, 20,000 random cells in all quadrants | 0 mismatches |
| ALL, 125 days, every second, 27 error cases | 0 s closer than 5 cm; nominal clearance at least 6 cm |
| HALF, 82 feasible days, every second, 27 error cases | 0 s closer than 5 cm; nominal clearance at least 5 cm |
| App's own `CollisionDetector` on the simulated motion of 3 days, both strategies | 0 clashes |
| Planner evaluation of the app's Counter-Rotation table at its rows | 12 conflict minutes in December, identical to the app's own count |

The verifier does not use the safety map. It rebuilds the real motion of both groups from the exported minute rows and tests every second. An early version of the planner failed this check on 5 November in a pointing-error case; the margin on tracker elevation was widened from 0.5° to 1° as a result.

## 7. Results over the season

![Energy lost per day](figures/fig3_season_loss.png)

- **Event days:** 125, from 20 October to 21 February.
- **ALL:** feasible on all 125 days. All panels are off the sun for 112 h in total, 54 minutes on an average event day, 95 minutes on the worst (27 January).
- **HALF:** feasible on 82 days: 20 Oct to 15 Nov, 7 Dec to 4 Jan and 27 Jan to 21 Feb. On those days it loses 1.15 % against 1.56 % for ALL. Around the solstice both cost the same, because the yielding half stays away from 11:30 to 13:10 local time.
- **Per-day choice:** HALF on 77 days, ALL on 48: 2.54 %.
- **Simple rule with nearly the same result:** HALF from 20 October to 15 November and from 27 January to 21 February, ALL in between: 2.56 %.

| Month | Event days | ALL: hours with all panels off the sun |
|---|---|---|
| October | 12 | 3.4 |
| November | 30 | 33.5 |
| December | 31 | 28.2 |
| January | 31 | 36.9 |
| February | 21 | 10.2 |

The margins are expensive: the same ALL plan without any margin would lose 1.94 %, but it then fails the ±30 s timing check on 114 days.

## 8. Sensitivity

| Case | Event days | ALL: energy lost | HALF feasible on | ALL or HALF per day |
|---|---|---|---|---|
| Base case (0.15 m, 5 cm, 5°/min, 30 s timing margin) | 125 | 2.95 % | 82 days | 2.54 % |
| Timing margin 10 s | 125 | 2.69 % | 83 days | 2.42 % |
| Motors 2.5°/min | 125 | 2.90 % | 25 days | 2.84 % |
| Motors 10°/min | 125 | 2.75 % | 125 days | 1.87 % |
| Motors 20°/min | 125 | 2.64 % | 125 days | 1.57 % |
| Clearance 10 cm | 174 | 5.79 % | 81 days | 5.03 % |
| Assembly depth 0.30 m | 192 | 6.84 % | 101 days | 5.50 % |
| Assembly depth 0.45 m | 232 | 11.5 % | 110 days | 9.6 % |

- **Motor speed** decides whether HALF is worth having. From 10°/min it works every day and cuts the loss by a third.
- **Depth and clearance** dominate the cost. The real depth of the tilting assembly is the most valuable number to obtain.
- **Depth 0.45 m:** on 19 days around the solstice no plan satisfies the 30 s timing margin. Near solstice noon the azimuth changes by 2.8° in 30 s, and with that mismatch between neighbours no common elevation is safe for an assembly that deep.

## 9. The existing strategies under the same check

All three were generated by `lcp/analysis/stow_strategy.py` with the GUI defaults for Oct 2025 to Feb 2026.

| Strategy | Motors | Days closer than 5 cm | Minutes closer than 5 cm | Days with contact | Minutes of contact |
|---|---|---|---|---|---|
| Clash Contour on half | followed exactly | 113 of 113 | 3,855 | 82 | 1,486 |
| | limited to 5°/min | 113 | 3,852 | 82 | 1,485 |
| Clash Contour on all panels | followed exactly | 113 | 179 | 0 | 0 |
| | limited to 5°/min | 113 | 224 | 6 | 0.85 |
| Counter-Rotation on half | followed exactly | 96 of 115 | 1,591 | 46 | 325 |
| | limited to 5°/min | 107 | 1,895 | 86 | 495 |

1. **Clash Contour on half.** The contour is the lowest elevation at which two parallel panels clash. It says nothing about a dipped panel beside a tracking one, and the generator never tests that pair. Example, 21 Dec 2025, 10:02 UTC: tracker at azimuth 40.6°, elevation 87.0°; dipped neighbour at the same azimuth, elevation 84.7°. The app's own box test with zero tolerance reports a collision with all four neighbours.
2. **Clash Contour on all panels** is the right idea and the basis of ALL. Two defects remain. The speed limit is applied with a 5-minute step on 1-minute data, so the table asks for up to 12.4°/min and the panels arrive late. The 0.5° buffer and the 1° azimuth bins leave no margin.
3. **Counter-Rotation** uses the right principle. Its rows are almost clean (12 conflict minutes in December by the app's own check). Between the morning and the afternoon window the table jumps: on 21 December it moves the azimuth by 78° in one minute. A 5°/min motor is still on its way when the afternoon window opens, and the panels are in contact for 235 s that day.

## 10. If one panel stops

Checked on six days: one panel freezes at any minute between 10:00 and 14:00 local time; its neighbours keep moving.

| Day (max. sun elevation) | Strategy | Ends in contact the same day | Shortest time to contact | Median |
|---|---|---|---|---|
| 28 Oct (77.5°) | ALL / HALF | 93 % / 93 to 96 % | 17 min / 15 min | 97 / 94 to 95 min |
| 5 Nov (80.0°) | ALL / HALF | 82 % / 84 to 87 % | 14 min / 12 min | 82 / 77 to 81 min |
| 21 Nov (84.2°) | ALL | 68 % | 8.7 min | 78 min |
| 21 Dec (87.7°) | ALL / HALF | 63 % / 61 to 76 % | 3.7 min / 3.5 min | 71 / 58 to 84 min |
| 21 Jan (84.1°) | ALL | 78 % | 8.8 min | 82 min |
| 10 Feb (78.5°) | ALL / HALF | 95 % / 95 to 100 % | 16 min / 13 min | 95 / 93 min |

At 1.70 m a stopped panel is hit by a moving neighbour in most cases, with any strategy and also with plain tracking. The supervision has to stop the four neighbours of a faulted drive within about 3 minutes. Stopping all panels at once is always safe: nothing moves, so no new contact can occur.

## 11. Limits

- Rigid boxes with the full 1.46 m outline over their depth. Frames, drives or fibre bundles outside the box are not modelled.
- Motor model: constant maximum speed, no acceleration, no backlash. The real limits must replace the 5°/min default.
- Wind deflection and structural tolerances are covered only by the 5 cm clearance and the planning margins.
- The energy numbers count direct beam only and ignore shading changes during a manoeuvre; the sun is above 75° at those times, so shading is negligible.
- The tables cover the 2025/26 ephemeris. Each new season needs tables generated from that season's ephemeris; the sun path shifts by up to 0.2° from year to year.
- HALF plans are only as good as the 1° planning grid; each one is accepted only after it passes the 1 s check.

## 12. Files, reproduction, output

```text
python studies/yield_strategy_2026_12/tests/core_test.py       # clash test vs app and LP method
python studies/yield_strategy_2026_12/tests/plan_test.py       # planner and verifier end to end
python studies/yield_strategy_2026_12/run_study.py             # season, full verification (~2 min)
python studies/yield_strategy_2026_12/run_study.py --sensitivity
python studies/yield_strategy_2026_12/eval_existing.py         # the app's three strategies
python studies/yield_strategy_2026_12/fault_analysis.py
python studies/yield_strategy_2026_12/make_figures.py
python studies/yield_strategy_2026_12/run_study.py --export-app-format OUT_DIR
```

Needs `numba` in addition to the app's requirements (`pip install numba`).

| File | Content |
|---|---|
| `ys_core.py` | fast clash test for two non-parallel panels |
| `ys_map.py` | 4D safety map |
| `ys_plan.py` | planners for ALL and HALF |
| `ys_eval.py` | 1 s simulation with rate-limited motors, 27-case verifier |
| `results/avoidance_table.csv` | the plan: one row per minute around every event, both groups |
| `results/daily.csv` | per day: off-sun minutes, energy lost, verification result, chosen strategy |
| `results/summary.json`, `sensitivity.json`, `existing_summary.json`, `fault_analysis.csv` | numbers behind sections 1 and 7 to 10 |

**`avoidance_table.csv`** columns: `time_utc`, `strategy` (ALL or HALF), `sun_az`, `sun_el`, then azimuth, elevation and mode for group A and group B. Azimuth is the true azimuth, 0 to 360°. On ALL days both groups carry the same values. On HALF days group A tracks and group B yields. Minutes not listed are plain tracking.

**`--export-app-format`** writes the ALL plan in the format the app exports today: the monthly sun CSV plus `Stow Elevation DEG`, `Stow Azimuth DEG`, `Stow mode`. In this file the three columns apply to every panel, not to one half.
