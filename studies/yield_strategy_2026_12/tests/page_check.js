// Loads the briefing page in headless Chromium and compares its controller and clash test with Python.
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const [page_path, input] = process.argv.slice(2);
  const data = JSON.parse(fs.readFileSync(input, 'utf8'));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1320, height: 900 } });
  let errors = 0, external = 0;
  page.on('pageerror', e => { errors++; console.error('pageerror', e.message); });
  page.on('console', m => { if (m.type() === 'error') { errors++; console.error('console', m.text()); } });
  page.on('request', r => { if (!r.url().startsWith('file:') && !r.url().startsWith('data:')) external++; });
  await page.goto('file://' + page_path);
  await page.waitForFunction(() => window.LCPAVOID);
  const res = await page.evaluate(d => {
    const L = window.LCPAVOID; let max = 0, mm = 0, rm = 0, cm = 0;
    for (const r of d.ref) {
      const c = L.ctrl(r.t * 1000);
      let da = Math.abs(c.az - r.az); da = Math.min(da, Math.abs(da - 360));
      const dd = Math.max(da * Math.cos(r.el * Math.PI / 180), Math.abs(c.el - r.el));
      if (dd > max) max = dd;
      if (c.mode !== r.mode) mm++;
      if (c.row !== r.row) rm++;
    }
    d.poses.forEach((p, i) => { const A = L.axes(p[0], p[1]), B = L.axes(p[2], p[3]); if ((L.clash4(A, B, 1.70, 0, 0.05) ? 1 : 0) !== d.hit[i]) cm++; });
    let lm = 0;
    d.lift.forEach((p, i) => { const A = L.axes(p[0], p[1]); if ((L.clash4(A, A, 1.70, p[2], 0.05) ? 1 : 0) !== d.lhit[i]) lm++; });
    return { max_deg: max, mode_mismatch: mm, row_mismatch: rm, clash_mismatch: cm, clash_cases: d.poses.length, lift_mismatch: lm, lift_cases: d.lift.length };
  }, data);
  await browser.close();
  console.log(JSON.stringify({ ...res, errors, external_requests: external }));
})();
