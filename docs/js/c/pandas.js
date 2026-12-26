fig('groupby', f => {
  const s = f.svg(230), R = [['Imphal', 120], ['Delhi', 72], ['Imphal', 110], ['Delhi', 320], ['Imphal', 160], ['Delhi', 375]], P = { Imphal: 'blue', Delhi: 'amber' }, g = s.g(), out = s.g();
  const rows = R.map(([c, v], i) => { const b = g.g(); b.box(0, 0, 62, 24, c, { r: 0, w: 1.2, size: 12, stroke: P[c], fill: P[c] + '-w' }); b.box(62, 0, 40, 24, v, { r: 0, w: 1.2, size: 12, stroke: P[c] }); return b; });
  const a = R.map((_, i) => [14, 28 + i * 28]), n = { Imphal: 0, Delhi: 0 }, b = R.map(([c]) => [132, (c === 'Imphal' ? 28 : 128) + n[c]++ * 25]); let cur = a.map(p => [...p]);
  const lab = ['the table', 'split into piles', 'one row for each']; lab.forEach((t, i) => s.text([14, 132, 252][i], 18, t, { size: 12, fill: 'pencil' }));
  f.steps(3, k => { const to = k ? b : a, from = cur.map(p => [...p]); f.tween(500, t => { cur = from.map((p, i) => [p[0] + (to[i][0] - p[0]) * t, p[1] + (to[i][1] - p[1]) * t]); rows.forEach((r, i) => r.move(...cur[i])); });
    out.clear(); if (k === 2) [['Imphal', 390, 53], ['Delhi', 767, 153]].forEach(([c, v, y]) => { out.arrow(238, y + 12, 250, y + 12, { stroke: P[c], head: 6 }); out.box(252, y, 56, 24, c, { r: 0, size: 12, stroke: P[c], fill: P[c] + '-w' }); out.box(308, y, 40, 24, v, { r: 0, size: 12, stroke: 'green', fill: 'green-w', bold: 1 }); });
    f.note(['The rows are in the order in which they were sold.', '<code>groupby("city")</code> sorts them into piles.', '<code>["total"].sum()</code> adds up each pile.'][k]); });
});
