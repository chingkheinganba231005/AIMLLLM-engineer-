fig('pvalue', f => {
  const s = f.svg(220), lf = n => { let t = 0; for (let i = 2; i <= n; i++) t += Math.log(i); return t; }, L = lf(100), P = Array.from({ length: 101 }, (_, k) => Math.exp(L - lf(k) - lf(100 - k) - 100 * Math.LN2)), X = k => 20 + (k - 30) * 8;
  const B = []; for (let k = 30; k <= 70; k++) B[k] = s.rect(X(k) + .8, 186 - P[k] * 2000, 6.4, P[k] * 2000, {}); s.line(20, 186, 348, 186, { stroke: 'pencil' }); [30, 40, 50, 60, 70].forEach(k => s.text(X(k) + 4, 204, k, { a: 'm', size: 11, fill: 'pencil' })); s.text(14, 22, 'number of heads in 100 tosses', { size: 12, fill: 'pencil' });
  const draw = v => { const d = Math.abs(v - 50); let p = 0; P.forEach((q, k) => { if (Math.abs(k - 50) >= d) p += q; }); B.forEach((b, k) => b.set({ fill: Math.abs(k - 50) >= d ? 'red' : 'blue-w', stroke: Math.abs(k - 50) >= d ? 'red' : 'blue', w: .8 })); f.note(`You saw ${v} heads. A fair coin does this, or something more extreme, with a probability of <strong>${p > .995 ? '1' : fmt(p, 3)}</strong>.`); };
  f.slider('heads that you saw', { min: 50, max: 70, step: 1, value: 61 }, draw); draw(61);
});
fig('sample', f => {
  const s = f.svg(240), p = f.plot(s, { x: [.2, 4], y: [100, 1e6], log: 'y', box: [66, 20, 276, 176], xt: [.5, 1, 2, 3, 4], fy: commas, xl: 'difference in percentage points', yl: 'visitors for each version' }), n = (q, d) => 15.7 * q * (1 - q) / d / d, c = p.fn(x => 1, { w: 2.6 }), d = p.dot(1, 1000, { fill: 'red', r: 6 });
  const draw = () => { const q = a.value / 100; c.to(x => n(q, x / 100)); d.to(b.value, n(q, b.value / 100)); f.note(`To tell ${a.value}% from ${+fmt(a.value + b.value, 1)}%, each version needs about <strong>${commas(+n(q, b.value / 100).toPrecision(2))}</strong> visitors.`); };
  const a = f.slider('share of buyers now', { min: 1, max: 50, step: 1, value: 8, show: v => v + '%' }, draw), b = f.slider('difference you want to see', { min: .2, max: 4, step: .1, value: 1, show: v => fmt(v, 1) + ' points' }, draw); draw();
});
fig('peeking', f => {
  const s = f.svg(230), p = f.plot(s, { x: [0, 30], y: [0, 1], box: [34, 18, 308, 170], xt: 6, yt: [0, .5, 1], xl: 'days', yl: 'p-value' }); p.g.rect(34, p.Y(.05), 308, p.Y(0) - p.Y(.05), { fill: 'red-w' }); const g = p.layer(); let seed = 2;
  const erfc = z => { const t = 1 / (1 + .3275911 * z); return (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-z * z); };
  const go = () => { const r = rand(seed++); g.clear(); let bad = 0; for (let k = 0; k < 12; k++) { let a = 0, b = 0, hit = false; const q = []; for (let d = 1; d <= 30; d++) { a += 20 + gauss(r) * 4.24; b += 20 + gauss(r) * 4.24; const n = 200 * d, m = (a + b) / 2 / n, v = erfc(Math.abs(a - b) / n / Math.sqrt(m * (1 - m) * 2 / n) / Math.SQRT2); q.push([d, v]); hit ||= v < .05; } bad += hit; p.curve(q, { stroke: hit ? 'red' : 'blue', w: hit ? 2 : 1.2, o: hit ? 1 : .6 }, g); } f.note(`<strong>${bad} of 12</strong> tests looked significant on at least one day, although nothing was going on.`); };
  f.button('Run twelve more', go); go();
});
