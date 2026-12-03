**Subject:** LCP spacing for clash-free tracking in DEC/JAN: simulation results

**Model and current geometry** (LCP-Sim, same model as last year, full Oct-Mar season at Koster, 5 s steps):

- LCP 1.46 × 1.46 m, clash body 0.15 m thick, pivot 0.38 m behind the glass
- Pivot spacing 1.70 × 1.70 m inside a 4x4 field; 2.30 m (X) / 2.40 m (Y) between fields
- Grid rotated 5.35° from north, Az-El tracking
- Clearance between panels: 5 cm (10 cm also checked)

**Today:** the panels clash on 115 days a year (25 Oct to 16 Feb), up to 70 min/day, between 11:00 and 13:20 local time. Maximum overlap is 26 cm (a corner reaching into the neighbour).

**1. Increase X and Y together**

- Minimum pivot spacing: **2.144 m with 5 cm clearance** (+44 cm, ×1.26), **2.22 m with 10 cm** (+52 cm, ×1.31). That's less than 1.4×.
- Why: near zenith the almost-flat LCP turns with the sun's azimuth. At 45° to the grid the corners point at each other, so the pivots must be at least one panel diagonal plus clearance apart. A 26 cm corner overlap at 45° means 37 cm along the pivot line, plus 7 cm for the clearance: 44 cm.

**2. Increase only X**

- **Not enough on a rectangular grid.** With Y = 1.70 m the N-S neighbours keep clashing (about 54 h/yr on 83 days), whatever X is.
- It works only with **staggered rows**: keep Y = 1.70 m, shift every other row by X/2, and use **X ≥ 2.62 m** (5 cm) or **X ≥ 2.86 m** (10 cm).
- Land per LCP inside a field: +60 % (uniform 2.15 m), +54 % (staggered).

**3. Gaps between 4x4 fields:** the 2.30 / 2.40 m gaps are already clash-free.

[Figure 1: fig5_layout_options.png]
*Today vs. the two clash-free options, same scale. Circle = space a panel sweeps when it turns near zenith; red = overlap.*

[Figure 2: fig4_clash_hours_vs_spacing.png]
*Clash hours per year vs. spacing. Only "X and Y together" and "X with staggered rows" reach zero.*

**Side effect: less self-shading (estimate).** The simulator's shading model (direct beam only, average-day DNI, repeating 4x4 fields) estimates that the annual shading loss drops from about 16 % today to about 7 % at 2.15 m, roughly **+10 % energy per LCP**, for about 40 % more land per LCP including the field gaps. Treat this as a first estimate, not a yield figure.

**To confirm with TKM:**

1. The real outline of the moving LCP (frame, drive, cables, fibres). Each extra cm of width adds 1.4 cm to the spacing.
2. Pivot placement and tracking tolerances. 5 cm clearance is tight; with 10 cm the answer is 2.22 m.

Full report with method and all figures: https://claude.ai/artifact/BZjJUNFKsF81QZavdvZtsi
