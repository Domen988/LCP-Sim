# Yield-strategy study, Dec 2026: getting the panels out of each other's way

The layout stays at 1.70 m, so the panels must avoid each other around noon in summer.
This folder checks the strategies that exist in the desktop app, adds a planner whose output
is verified second by second, and measures what the avoidance costs.

- **Report:** [`REPORT.md`](REPORT.md)
- **The plan:** [`results/avoidance_table.csv`](results/avoidance_table.csv) (one row per minute around every event, both checkerboard groups)

Short version:

- Lowering the elevation of one half of the checkerboard ("Clash Contour" on half) does not keep the panels apart.
- Two manoeuvres do: ALL (every panel lowers its elevation together) and HALF (one half tracks, the other half moves in azimuth and elevation). The planner picks the cheaper one per day.
- With 5 deg/min motors, 0.15 m panel depth and 5 cm clearance the avoidance costs 2.5 to 3.0 % of the annual direct-beam energy.

Run order and file list: see section 12 of the report. Needs `numba` on top of the app's requirements.
