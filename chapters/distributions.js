const bell = (x, m = 0, q = 1) => Math.exp(-((x - m) ** 2) / 2 / q / q) / q / Math.sqrt(2 * Math.PI);
fig('normal', f => {
  const s = f.svg(240), p = f.plot(s, { x: [-6, 6], y: [0, .85], box: [20, 14, 320, 194], xt: [-6, -4, -2, 0, 2, 4, 6], yt: 0 }), a = p.layer().path('', { fill: 'blue-w', stroke: 'none' }), c = p.fn(x => bell(x), { w: 2.5 });
  const erf = z => { const t = 1 / (1 + .3275911 * z); return 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-z * z); };
  const draw = () => { const M = m.value, S = q.value, K = k.value; c.to(x => bell(x, M, S)); const lo = M - K * S, hi = M + K * S, n = 80; let d = `M${p.X(lo)} ${p.Y(0)}`; for (let i = 0; i <= n; i++) { const x = lo + (hi - lo) * i / n; d += `L${p.X(x).toFixed(1)} ${p.Y(bell(x, M, S)).toFixed(1)}`; } a.set({ d: d + `L${p.X(hi)} ${p.Y(0)}Z` }); f.note(`<strong>${fmt(100 * erf(K / Math.SQRT2), 1)} percent</strong> of the values lie between ${fmt(lo, 1)} and ${fmt(hi, 1)}.`); };
  const m = f.slider('mean', { min: -3, max: 3, step: .1, value: 0, show: v => fmt(v, 1) }, draw), q = f.slider('standard deviation', { min: .5, max: 2.5, step: .1, value: 1.2, show: v => fmt(v, 1) }, draw), k = f.slider('distance, in standard deviations', { min: .1, max: 3, step: .1, value: 1, show: v => fmt(v, 1) }, draw); draw();
});
fig('clt', f => {
  const s = f.svg(230), p = f.plot(s, { x: [.4, 6.6], y: [0, 1], box: [20, 14, 320, 184], xt: [1, 2, 3, 4, 5, 6], yt: 0 }), g = p.layer(), c = p.fn(x => 0, { stroke: 'amber', w: 2 });
  const N = [1, 2, 3, 5, 10, 30], draw = i => { const n = N[i]; let d = [1]; for (let k = 0; k < n; k++) { const e = Array(d.length + 5).fill(0); d.forEach((v, j) => { for (let q = 0; q < 6; q++) e[j + q] += v / 6; }); d = e; } const top = Math.max(...d); g.clear(); const w = Math.max(1.4, 320 / 6.2 / n * .86); d.forEach((v, j) => { const h = v / top * 165, x = p.X((n + j) / n); g.rect(x - w / 2, 198 - h, w, h, { fill: 'blue-w', stroke: 'blue', w: n > 9 ? .5 : 1 }); });
    const sd = Math.sqrt(35 / 12 / n); c.to(x => Math.exp(-((x - 3.5) ** 2) / 2 / sd / sd) * 165 / 184).show(n > 1); f.note(`The average of ${n} ${n > 1 ? 'dice' : 'die'}. Its standard deviation is ${fmt(sd)}.${n > 1 ? ' The amber line is the bell curve.' : ''}`); };
  f.slider('number of dice', { min: 0, max: 5, step: 1, value: 0, show: i => N[i] }, draw); draw(0);
});
fig('softmax', f => {
  const s = f.svg(170), L = ['cat', 'dog', 'bird'], B = L.map((n, i) => { const y = 20 + i * 48; s.text(16, y + 21, n, { bold: 1, size: 14 }); return [s.rect(60, y, 0, 32, { fill: 'green-w', stroke: 'green', r: 3 }), s.text(0, y + 21, '', { bold: 1 })]; });
  const draw = () => { const e = S.map(q => Math.exp(q.value)), t = e.reduce((a, b) => a + b); e.forEach((v, i) => { const w = v / t * 220; B[i][0].set({ width: w }); B[i][1].set({ x: 68 + w }).write(fmt(v / t, 3)); }); };
  const S = L.map((n, i) => f.slider(`score for ${n}`, { min: -4, max: 4, step: .1, value: [2, 1, -1][i], show: v => fmt(v, 1) }, draw)); draw();
});
fig('corr', f => {
  const s = f.svg(260), p = f.plot(s, { x: [-3.2, 3.2], y: [-3.2, 3.2], box: [55, 10, 250, 240], xt: 0, yt: 0 }), r = rand(8), Z = Array.from({ length: 100 }, () => [gauss(r), gauss(r)]);
  const c = (a, b) => { const ma = a.reduce((x, y) => x + y) / 100, mb = b.reduce((x, y) => x + y) / 100; let u = 0, v = 0, w = 0; a.forEach((x, i) => { u += (x - ma) * (b[i] - mb); v += (x - ma) ** 2; w += (b[i] - mb) ** 2; }); return u / Math.sqrt(v * w); }, x0 = Z.map(z => z[0]), r0 = c(x0, Z.map(z => z[1]));
  const sd = Math.sqrt(1 - r0 * r0), e = Z.map(z => (z[1] - r0 * z[0]) / sd), D = Z.map(z => p.dot(z[0], z[1], { r: 3.4, o: .75 }));
  const draw = v => { const y = Z.map((z, i) => v * z[0] + Math.sqrt(1 - v * v) * e[i]); D.forEach((d, i) => d.to(z_(Z[i][0]), z_(y[i]))); }, z_ = v => Math.max(-3.2, Math.min(3.2, v)); f.slider('correlation', { min: -1, max: 1, step: .05, value: .7, show: v => fmt(v) }, draw); draw(.7);
});
