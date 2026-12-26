fig('join', f => {
  const s = f.svg(250), C = [[1, 'Leima'], [2, 'Sana'], [3, 'Tomba'], [5, 'Memcha']], O = [[101, 1, 250], [102, 2, 90], [103, 1, 120], [107, 3, 150]], g = s.g(), pen = ['blue', 'amber', 'violet', 'red'];
  s.text(16, 24, 'customers', { bold: 1 }); s.text(210, 24, 'orders', { bold: 1 }); s.text(16, 148, 'result', { bold: 1 });
  C.forEach(([i, n], k) => { s.box(16, 32 + k * 24, 26, 22, i, { size: 12, r: 0, stroke: pen[k], fill: pen[k] + '-w' }); s.box(42, 32 + k * 24, 78, 22, n, { size: 12, r: 0, stroke: pen[k] }); });
  O.forEach(([i, c, a], k) => { const p = pen[c - 1]; s.box(210, 32 + k * 24, 30, 22, c, { size: 12, r: 0, stroke: p, fill: p + '-w' }); s.box(240, 32 + k * 24, 50, 22, i, { size: 12, r: 0, stroke: p }); s.box(290, 32 + k * 24, 50, 22, a, { size: 12, r: 0, stroke: p }); s.line(122, 43 + C.findIndex(x => x[0] === c) * 24, 208, 43 + k * 24, { stroke: p, w: 1.6 }); });
  f.pick(['JOIN', 'LEFT JOIN'], k => {
    g.clear(); const R = O.map(([, c, a]) => [C.find(x => x[0] === c)[1], a, pen[c - 1]]).sort((a, b) => (a[0] < b[0] ? -1 : 1)); if (k) R.push(['Memcha', 'NULL', 'red']);
    R.forEach(([n, a, p], i) => { const x = 16 + (i % 2) * 168, y = 156 + (i >> 1) * 27; g.box(x, y, 92, 23, n, { size: 12, r: 0, stroke: p, fill: p + '-w' }); g.box(x + 92, y, 62, 23, a, { size: 12, r: 0, stroke: p }); });
    f.note(k ? 'Every customer is kept. Where there is no order, the database writes NULL.' : 'Only customers with an order appear. Leima appears twice because she has two orders here.');
  });
});
