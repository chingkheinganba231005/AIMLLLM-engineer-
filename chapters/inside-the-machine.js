fig('ladder', f => {
  const s = f.svg(300), L = [['Register', 0.3e-9, 'about a kilobyte'], ['L1 cache', 1e-9, '50 to 100 KB'], ['L2 cache', 4e-9, '1 to 2 MB'], ['L3 cache', 2e-8, 'tens of MB'], ['Main memory', 9e-8, 'tens of GB'], ['Fast disk (SSD)', 1e-4, 'terabytes'], ['A server across\nthe ocean', .2, '']];
  const real = t => (t < 1e-6 ? `${+(t * 1e9).toPrecision(1)} ns` : t < 1e-3 ? `${Math.round(t * 1e6)} \u00b5s` : `${Math.round(t * 1e3)} ms`), slow = t => { const x = t / 0.3e-9; return x < 100 ? `${Math.round(x)} s` : x < 6000 ? `${Math.round(x / 60)} minutes` : x < 3.15e7 ? `${Math.round(x / 86400)} days` : `${Math.round(x / 3.15e7)} years`; };
  const r = L.map(([n, t, z], i) => { const y = 8 + i * 41, two = n.includes('\n'); s.text(12, y + (two ? 13 : 16), n, { bold: 1, size: 12.5 }); if (z) s.text(12, y + 30, z, { size: 11, fill: 'pencil' }); const c = i < 4 ? 'green' : i === 4 ? 'amber' : 'red'; return [s.rect(126, y, 8 + i * 22, 32, { r: 3, fill: c + '-w', stroke: c, w: 1.2 }), s.text(142 + i * 22, y + 21, '', { bold: 1 }), t]; });
  f.pick(['Real time', 'One step = one second'], k => r.forEach(([, t, v]) => t.write(k ? slow(v) : real(v))));
});
fig('lines', f => {
  const N = 8, c = 30, s = f.svg(264), g = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => s.rect(60 + j * c, 12 + i * c, c, c, { stroke: 'pencil', w: .8, fill: 'paper' })));
  let run, col = 0, k = 0, trips = 0, last = 0, cache = [];
  const reset = () => { run && run.stop(); k = trips = 0; cache = []; g.flat().forEach(x => x.set({ fill: 'paper' })); f.note('Press Go. Blue has been fetched, and amber is being used.'); };
  const one = () => { const i = col ? k % N : k / N | 0, j = col ? k / N | 0 : k % N; if (!cache.includes(i)) { cache.push(i); trips++; if (cache.length > 2) cache.shift(); }
    g.forEach((r, a) => r.forEach((x, b) => { const done = col ? b < j || (b === j && a < i) : a < i || (a === i && b < j); x.set({ fill: a === i && b === j ? 'amber' : cache.includes(a) ? 'blue-w' : done ? 'pencil-w' : 'paper' }); }));
    k++; f.note(`${k} numbers used, <strong>${trips} trips</strong> to memory. The cache here holds two rows.`); return k < N * N; };
  f.pick(['Along the rows', 'Down the columns'], q => { col = q; reset(); });
  f.button('Go', () => { reset(); if (matchMedia('(prefers-reduced-motion: reduce)').matches) { while (one()); return; } run = f.loop((d, t) => { if (t - last < .07) return; last = t; return one(); }); });
});
fig('race', f => {
  const s = f.svg(200), g = s.g(); s.box(130, 14, 100, 40, '', { stroke: 'ink' }); s.text(180, 72, 'count in memory', { a: 'm', size: 12, fill: 'pencil' }); const m = s.text(180, 42, '5', { a: 'm', size: 22, bold: 1 });
  s.text(70, 100, 'Thread A', { a: 'm', bold: 1, fill: 'blue' }); s.text(290, 100, 'Thread B', { a: 'm', bold: 1, fill: 'amber' });
  const O = [[['A', 'reads 5', 5, 5], ['A', 'adds one', 5, 6], ['A', 'writes 6', 6, 6], ['B', 'reads 6', 6, 6], ['B', 'adds one', 6, 7], ['B', 'writes 7', 7, 7]], [['A', 'reads 5', 5, 5], ['B', 'reads 5', 5, 5], ['A', 'adds one', 5, 6], ['B', 'adds one', 5, 6], ['A', 'writes 6', 6, 6], ['B', 'writes 6', 6, 6]]];
  let o = 0, go = null; const draw = i => { g.clear(); const h = { A: null, B: null }; O[o].slice(0, i).forEach(([w, t, mm, v]) => { h[w] = [t, v]; m.write(mm); }); if (!i) m.write(5); for (const w of 'AB') { const x = w === 'A' ? 20 : 240, on = i && O[o][i - 1][0] === w, c = w === 'A' ? 'blue' : 'amber'; g.box(x, 110, 100, 44, h[w] ? h[w][1] : '', { size: 18, bold: 1, stroke: c, fill: on ? c + '-w' : 'paper' }); if (h[w]) g.text(x + 50, 176, h[w][0], { a: 'm', bold: on }); }
    f.note(!i ? 'The count is 5, and both threads want to add one.' : i === 6 ? (o ? 'Both have finished, and the count is <strong>6</strong>. One visitor was lost.' : 'Both have finished, and the count is <strong>7</strong>, as it should be.') : `Thread ${O[o][i - 1][0]} ${O[o][i - 1][1]}.`); };
  f.pick(['One after the other', 'At the same time'], k => { o = k; go && go(0); }); go = f.steps(7, draw);
});
