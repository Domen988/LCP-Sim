#!/usr/bin/env python3
"""
Render REPORT.md as a standalone page (report.html, next to figures/).

    pip install markdown
    python studies/spacing_2026_12/build_report_html.py
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown

STUDY = Path(__file__).resolve().parent

HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LCP spacing study</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Spectral:wght@500;600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* VOICE work: a technical report for the project lead and TKM, conclusion first
   IDEA a journal article: one reading column, wide figures breaking out
   PICTURE the options chart (clash hours vs spacing) under the finding
   COLOUR white ground, ink #14110f, ultramarine #1d2bd8 for links and rules
   TYPE Spectral 500 headings + Inter text
   LAYOUT title and answer across the top, chart beneath; phone stacks the same order */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d0e18);--ink:light-dark(#14110f,#ecebf2);--soft:light-dark(#55524e,#a9a8b6);--rule:light-dark(#e4e4ea,#262838);--acc:light-dark(#1d2bd8,#8d96ff);--panel:light-dark(#f5f5f8,#151726)}
:root[data-theme=light]{color-scheme:light}
:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
.wrap{max-width:1040px;margin:0 auto;padding:0 max(5vw,16px)}
.col{max-width:760px}
header{padding-block:clamp(28px,5vw,56px) 12px}
h1,h2,h3{font-family:Spectral,Georgia,serif;font-weight:500;line-height:1.1;letter-spacing:-.01em;text-wrap:balance}
h1{font-size:clamp(32px,4.6vw,48px);margin:0 0 14px;font-weight:600}
h2{font-size:28px;margin:52px 0 12px;padding-top:18px;border-top:1px solid var(--rule)}
h3{font-size:21px;margin:34px 0 8px}
.lede{font-size:19px;line-height:1.5;margin:0 0 10px}
.meta{color:var(--soft);font-size:14px;margin:0}
nav.scroll{display:flex;gap:18px;overflow-x:auto;padding:12px 0;border-block:1px solid var(--rule);margin:22px 0 0;font-size:14px;white-space:nowrap}
nav.scroll a{flex:none}
@media(min-width:900px){nav.scroll{position:sticky;top:0;background:var(--bg);z-index:2}}
a{color:var(--acc)}
figure{margin:18px 0 8px;background:#fff;border:1px solid var(--rule);border-radius:6px;padding:10px}
figure img{display:block;width:100%;height:auto}
figcaption{color:#55524e;font-size:13.5px;padding:8px 4px 0}
.hero figure{margin-top:20px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14.5px;margin:12px 0 18px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;border-bottom:1.5px solid var(--ink)}
tr:nth-child(even) td{background:var(--panel)}
code{font-size:.9em;overflow-wrap:anywhere;background:var(--panel);padding:1px 4px;border-radius:3px}
pre{overflow-x:auto;background:var(--panel);padding:12px 14px;border-radius:6px;font-size:13.5px}
pre code{background:none;padding:0}
li{margin:4px 0}
footer{color:var(--soft);font-size:13.5px;padding:40px 0 56px}
@media(max-width:600px){body{font-size:16px}table{font-size:13px}th,td{padding:6px 5px}h2{font-size:24px}}
</style>
</head>
<body>
"""

HERO = """<div class="wrap"><header class="hero">
<h1>The LCPs need 2.15&nbsp;m between pivots to stop clashing</h1>
<div class="col">
<p class="lede">With a 5 cm clearance the pivot spacing has to grow from 1.70 m to at least 2.144 m (factor 1.26), or to 2.22 m (factor 1.31) with 10 cm. Increasing only X cannot remove the clashes; a staggered layout with Y kept at 1.70 m and X = 2.62 m can.</p>
<p class="meta">Technical report, 3 December 2026 &middot; LCP-Sim spacing study &middot; Koster plant</p>
</div>
<figure><img src="figures/fig4_clash_hours_vs_spacing.png" alt="Clash hours per year against spacing for three layout options and two clearances">
<figcaption>Clash hours per year at Koster for three ways of widening the grid. Only the blue and green options reach zero.</figcaption></figure>
<nav class="scroll">{nav}</nav>
</header>
<main class="col">
"""

TAIL = """</main>
<footer class="col">Generated from <code>studies/spacing_2026_12/REPORT.md</code> in the LCP-Sim repository (branch <code>claude/happy-thompson-dkmjqg</code>). All numbers come from the scripts in that folder.</footer>
</div>
</body>
</html>
"""


def main():
    md = (STUDY / "REPORT.md").read_text(encoding="utf-8")
    # The title and date lines are replaced by the hero
    md = md.split("\n## 1. Answers", 1)[1]
    md = "## 1. Answers" + md
    # Figure 4 is shown at the top of the page
    md = md.replace("![Clash hours vs spacing](figures/fig4_clash_hours_vs_spacing.png)",
                    "*The chart at the top of the page shows these sweeps.*")
    html = markdown.markdown(md, extensions=["tables", "fenced_code", "toc"])
    html = html.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" /></p>',
                  r'<figure><img src="\2" alt="\1"><figcaption>\1</figcaption></figure>', html)
    heads = re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>', html)
    def short(t):
        t = re.sub(r"^\d+\. ", "", t)
        t = re.sub(r"^Appendix [A-Z]: ", "", t)
        return re.sub(r" \(.*\)$", "", t.split(":")[0])
    nav = "".join(f'<a href="#{i}">{short(t)}</a>' for i, t in heads)
    out = HEAD + HERO.replace("{nav}", nav) + html + TAIL
    (STUDY / "report.html").write_text(out, encoding="utf-8")
    print("wrote", STUDY / "report.html")


if __name__ == "__main__":
    main()
