# Checkerboard avoidance: drive speed and controller implementation

Follow-up to [`REPORT.md`](REPORT.md), 10 December 2026.
Team briefing page (interactive, one offline file): [`LCP_clash_avoidance.html`](LCP_clash_avoidance.html).

## 1. Scope

Decisions taken after the first report:

- The "all panels lower together" manoeuvre is out. The panels are sensitive to pointing error, so a
  strategy that takes every panel off the sun is not acceptable.
- Only the checkerboard strategy remains: group A tracks all day, group B (every second panel) lowers
  its elevation and turns against the sun for part of the midday period.
- The drives are faster than the 5 deg/min assumed in the first report. The question is the smallest
  speed that makes the checkerboard strategy work on every day.
- Geometry is unchanged and equal to the LCP-Sim defaults: panel box 1.46 x 1.46 x 0.15 m, glass 0.38 m
  above the pivot, pivot spacing 1.70 m, grid turned 5.35 deg from north, clearance 5 cm, elevation limit 15 deg.

Margins are the same as in the first report: group B may be 30 s early or late relative to group A,
each panel may point 0.5 deg off, and the plan uses 80 % of the drive speed.

## 2. Answer

| | |
|---|---|
| Smallest drive speed, both axes equal | **10 deg/min** (plan at 8 deg/min) |
| Limiting axis | azimuth. With 10 deg/min in azimuth, 2.5 deg/min in elevation is enough |
| Days a year with an avoidance move | 125 (20 Oct to 21 Feb) |
| Group B off the sun | 143 h a year, longest single day 116 to 120 min |
| Direct sunlight given up, whole field | 1.87 % of the yearly DNI |
| Clash-free | yes: 0 seconds below 5 cm in 27 error cases, every day, five seasons |
| Change to the installation | none, software only |

## 3. Drive speed

Season 2025/26, project sun tables, full verification (27 cases per day). `motor_speed.py`.

| Drive, both axes | Plan speed | Days with a valid move | Group B off the sun | DNI given up |
|---|---|---|---|---|
| 5 deg/min | 4 | 82 of 125 | | |
| 6.25 | 5 | 105 of 125 | | |
| 7.5 | 6 | 114 of 125 | | |
| 8.75 | 7 | 123 of 125 | | |
| **10** | **8** | **125 of 125** | **143.0 h** | **1.87 %** |
| 12.5 | 10 | 125 of 125 | 133.8 h | 1.75 % |
| 15 | 12 | 125 of 125 | 128.0 h | 1.68 % |
| 20 | 16 | 125 of 125 | 119.3 h | 1.57 % |

The planner works on a 1 deg grid with 1-min knots, so plan speeds are whole deg/min and the scan
resolves the drive speed in steps of 1.25 deg/min.

Days without a valid move at lower speeds lie between mid-November and early December and in January.
Those are the days with the longest clash periods (60 to 70 min).

Different speeds on the two axes (same season, same margins, all rows with totals fully verified):

| Azimuth drive | Elevation drive | Days with a valid move | Group B off the sun | DNI given up |
|---|---|---|---|---|
| 10 | 10 | 125 of 125 | 143.0 h | 1.87 % |
| 10 | 5 | 125 of 125 | 151.3 h | 1.98 % |
| 10 | 3.75 | 125 of 125 | 156.1 h | 2.04 % |
| 10 | 2.5 | 125 of 125 | 166.8 h | 2.18 % |
| 10 | 1.25 | 82 of 125 | | |
| 8.75 | 10 | 123 of 125 | | |
| 7.5 | 10 | 114 of 125 | | |
| 6.25 | 10 | 105 of 125 | | |

The azimuth drive sets the limit. For comparison: tracking alone needs 5.64 deg/min in azimuth at
the December solstice.

Without any reserve (no timing margin, no pointing margin, plan at full drive speed) the search first
finds a move for every day at 6 deg/min. Those moves sit on the edge of the 5 cm clearance and fail
the second-by-second check on most days, so 6 deg/min is the floor set by geometry and not a design value.

## 4. Controller implementation

Today: `sun position -> every panel`. New: a fixed assignment of each panel to group A or B, a lookup
that gives group B its pose, and supervision. Two ways to store the lookup were built and checked.

### Route A: declination map (one table for every year)

The sun's path over the plant on one day depends only on the sun's declination that day. The table
has one row per declination and one entry per minute from solar noon (hour angle x 4). An entry is
a pose (azimuth, elevation) for group B or TRACK.

```
every cycle, t = UTC time:
    sun_az, sun_el = sun_position(t)                 # as today; group A goes there

    declination = asin(sin(lat) sin(sun_el) + cos(lat) cos(sun_el) cos(sun_az))
    hour_angle  = atan2(-sin(sun_az) cos(sun_el), (sin(sun_el) - sin(lat) sin(declination)) / cos(lat))

    once a day:  row = row whose declination is nearest to the declination at today's solar noon
    m = 4 * hour_angle [deg]                         # minutes from solar noon
    k = floor(m);  f = m - k
    p0 = row[k];  p1 = row[k + 1]
    both TRACK   -> group B follows the sun
    otherwise    -> a TRACK entry stands for sun_position at that minute; group B = p0 + f (p1 - p0)
```

- 283 rows from declination -23.46 deg to -8.80 deg, 269 of them with a move, 23,145 entries.
  The 14 rows nearest to the equinox side are empty, which confirms that the range is wide enough.
- Rows are spaced by 0.7 % of the noon zenith distance: 0.017 deg apart at the solstice, where the sun's
  azimuth reacts most strongly to the declination, and 0.12 deg at the ends of the season.
- Each row is planned by the same planner as before on a model day with constant declination.
- The table is computed once (7 min). It changes only with the geometry, the clearance or the drive speed.
- **Rule:** declination and hour angle must come from the sun position that group A follows (the two
  formulas above do that). When the lookup ran on a second sun algorithm that differed by up to 0.1 deg
  from the tables group A followed, 3 days near the solstice lost part of their margin (up to 3 s in
  one error case). With the rule, all days pass.

Files: `results/declination_map_10.csv` (readable), `results/declination_map_10.npz` (arrays).

### Route B: dated tables (one table per calendar date)

The same poses stored against UTC minutes, as LCP-Sim exports today. The controller reads the rows of
the current and the next minute and interpolates.

- Simplest controller logic.
- The tables belong to their dates. From one year to the next the same calendar date finds the sun up
  to 0.27 deg of declination and 22 s away from where it was. After four years the difference is 0.01 deg
  and 1 s, so a four-year set could be reused.
- A set has to be generated, checked and loaded per season or per four-year cycle.

File: `results/dated_table_2026_27_10.csv` (current season, 10,850 rows).

### Both routes, five seasons

Second-by-second simulation with speed-limited drives, every day with the sun above 65 deg, 27 error
cases per day. `controller_study.py`.

| Season | Sun data | Route A | Days failing | Route B | Days failing |
|---|---|---|---|---|---|
| 2025/26 | project sun tables | 125 days, 143.5 h, 1.88 % | 0 | 125 days, 143.0 h, 1.87 % | 0 |
| 2026/27 | SPA (pvlib) | 125 days, 143.0 h, 1.87 % | 0 | 125 days, 143.1 h, 1.87 % | 0 |
| 2027/28 | SPA (pvlib) | 124 days, 142.9 h, 1.87 % | 0 | 124 days, 143.1 h, 1.87 % | 0 |
| 2028/29 | SPA (pvlib) | 125 days, 143.0 h, 1.87 % | 0 | 125 days, 143.1 h, 1.87 % | 0 |
| 2029/30 | SPA (pvlib) | 125 days, 143.0 h, 1.87 % | 0 | 125 days, 143.6 h, 1.88 % | 0 |

746 days checked per route. Both routes cost the same. Route A needs no yearly maintenance, so it is
the recommended one.

## 5. What the move needs from the hardware

- Azimuth drive 10 deg/min, elevation drive at least 2.5 deg/min (section 3), plus acceleration that fits
  inside the 20 % speed reserve.
- Elevation down to 17 deg (drive limit 15 deg).
- Azimuth: group B uses compass directions from 281 deg through north to 77 deg, which lies inside the range
  normal tracking already covers. The largest azimuth difference between the two groups is 138 deg.
- A common clock for both groups; 30 s of relative timing error is covered.

## 6. Other findings

- Lowering alone: for 49 % of the sun positions that cause a clash there is no free elevation at the
  same azimuth (`results/dip_only.json`). That is why group B has to turn as well.
- Only the four direct neighbours matter. Two panels whose pivots are more than 2.25 m apart cannot
  come within 5 cm in any pose (the box fits in a sphere of 1.10 m around the pivot). Diagonal neighbours
  (2.40 m) and panels across the field gaps (2.30 m, 2.40 m) are therefore always clear, and each 4 x 4
  field can be assigned on its own.
- The two groups are interchangeable, so the roles can alternate from day to day.
- A panel that stops while its neighbours keep moving can be reached by a neighbour in as little as
  3.8 min (21 December, `results/fault_analysis_10.csv`). This holds for any strategy, plain tracking included.
- Open: the sequence that brings the panels back after a stop inside the midday period, and wind stow
  during that period. The table describes one continuous motion; driving straight to the current
  setpoints from an arbitrary state is not covered by the checks.

## 7. The briefing page

`LCP_clash_avoidance.html` is one self-contained file (about 150 kB, no network access). It contains the
full route A table and runs the same lookup in JavaScript.

- Section 1: 3D model of a 4 x 4 field for any day of the seasons 2025/26 to 2030/31, with the day
  chart and the map of allowed group B poses.
- Section 3: models of the two hardware alternatives (wider spacing, raising every second panel) with
  their yearly curves from the two earlier studies.
- Sections 4 and 5: controller logic and rollout steps.

Checks (`tests/page_check.py`, headless Chromium): group B setpoints equal to the Python controller at
4,800 instants (largest difference 2e-8 deg, same table row and mode), clash test equal in 3,000
random panel pairs and 3,000 lifted cases, no script errors, no external requests.

## 8. Reproduce

```
python studies/yield_strategy_2026_12/motor_speed.py                  # section 3, first table  (25 min)
python studies/yield_strategy_2026_12/motor_speed.py --axes           # section 3, second table
python studies/yield_strategy_2026_12/controller_study.py 10          # build the map, check both routes (25 min)
python studies/yield_strategy_2026_12/controller_study.py 10 2026/27 --export-dated
python studies/yield_strategy_2026_12/fault_analysis.py 10
python studies/yield_strategy_2026_12/page/build_page.py 10           # writes LCP_clash_avoidance.html
python studies/yield_strategy_2026_12/tests/page_check.py 10          # then build the page once more
```

| File | Content |
|---|---|
| `ys_controller.py` | both controllers as they would run in the plant, NOAA sun equations, map builder |
| `controller_study.py` | map build, five-season check of both routes, dated-table export |
| `motor_speed.py` | drive-speed scan |
| `page/` | page template, script and build |
| `results/motor_speed.json`, `motor_axes.json`, `controller_routes_10.json` | numbers quoted above |
