# Yield-strategy study, Dec 2026: getting the panels out of each other's way

The layout stays at 1.70 m, so the panels must avoid each other around noon in summer.
This folder checks the strategies that exist in the desktop app, adds a planner whose output
is verified second by second, and measures what the avoidance costs.

- **Team briefing page:** [`LCP_clash_avoidance.html`](LCP_clash_avoidance.html) (interactive, one file, works offline)
- **Follow-up, checkerboard only:** [`CHECKERBOARD.md`](CHECKERBOARD.md) (smallest drive speed, controller implementation, 10 Dec 2026)
- **First report:** [`REPORT.md`](REPORT.md)
- **The plan:** [`results/avoidance_table.csv`](results/avoidance_table.csv) (one row per minute around every event, both checkerboard groups)

Short version:

- Lowering the elevation of one half of the checkerboard ("Clash Contour" on half) does not keep the panels apart.
- Two manoeuvres do: ALL (every panel lowers its elevation together) and HALF (one half tracks, the other half moves in azimuth and elevation). The planner picks the cheaper one per day.
- With 5 deg/min motors, 0.15 m panel depth and 5 cm clearance the avoidance costs 2.5 to 3.0 % of the annual direct-beam energy.

Follow-up (the all-panel manoeuvre was dropped, the drives are faster than 5 deg/min):

- The checkerboard strategy alone works on every day once the azimuth drive reaches 10 deg/min. The elevation drive may be as slow as 2.5 deg/min.
- It costs 1.87 % of the annual direct-beam energy and needs no change to the installation.
- Two controller forms are built and checked on five seasons: a declination map that is valid every year, and dated tables.

Run order and file list: section 12 of the first report and section 8 of the follow-up. Needs `numba` on top of the app's requirements.
