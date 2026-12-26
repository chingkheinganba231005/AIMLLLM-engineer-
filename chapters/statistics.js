fig('polls', f => {
  const s = f.svg(230), X = v => 20 + v * 320, g = s.g(); s.line(20, 190, 340, 190, { stroke: 'pencil' }); [0, .2, .4, .6, .8, 1].forEach(v => { s.line(X(v), 190, X(v), 195, { stroke: 'pencil' }); s.text(X(v), 210, `${v * 100}%`, { a: 'm', size: 11, fill: 'pencil' }); }); s.line(X(.4), 14, X(.4), 190, { stroke: 'green', w: 2, dash: '4 4' }); s.text(X(.4) + 6, 24, 'the truth', { size: 12, fill: 'green' });
  let seed = 1; const N = [10, 25, 100, 400, 1000]; const draw = () => { const n = N[a.value], r = rand(seed++), H = {}, V = []; g.clear(); let far = 0; for (let k = 0; k < 200; k++) { let h = 0; for (let i = 0; i < n; i++) h += r() < .4; const v = h / n, b = Math.round(v * 64); H[b] = (H[b] || 0) + 1; V.push([b, H[b]]); far = Math.max(far, Math.abs(v - .4)); } const gap = Math.min(5, 156 / Math.max(...Object.values(H))); V.forEach(([b, k]) => g.circle(20 + b * 5, 188 - k * gap, 2.3, { fill: 'blue' })); f.note(`200 surveys with ${commas(n)} people each. The worst one was off by <strong>${Math.round(far * 100)} points</strong>.`); };
  const a = f.slider('people in each survey', { min: 0, max: 4, step: 1, value: 1, show: i => commas(N[i]) }, draw); f.button('Ask again', draw); draw();
});
fig('intervals', f => {
  const s = f.svg(250), g = s.g(), X = v => 180 + (v - .4) * 620; s.line(X(.4), 8, X(.4), 242, { stroke: 'green', w: 2, dash: '4 4' }); let seed = 5;
  const go = () => { const r = rand(seed++), n = 200; let miss = 0; g.clear(); for (let k = 0; k < 40; k++) { let h = 0; for (let i = 0; i < n; i++) h += r() < .4; const p = h / n, e = 1.96 * Math.sqrt(p * (1 - p) / n), bad = Math.abs(p - .4) > e, y = 12 + k * 5.8; miss += bad; g.line(X(p - e), y, X(p + e), y, { stroke: bad ? 'red' : 'blue', w: bad ? 3 : 1.6 }); g.circle(X(p), y, 2.2, { fill: bad ? 'red' : 'blue' }); } f.note(`<strong>${miss} of 40</strong> ranges ${miss === 1 ? 'misses' : 'miss'} the true value. On average it should be 2.`); };
  f.button('Do forty more', go); go();
});
fig('bias', f => {
  const s = f.svg(180), r = rand(4); [['little of both', 0, .5], ['chance', 0, 1.6], ['bias', 1, .5]].forEach(([t, b, w], i) => { const x = 62 + i * 118, y = 80; [48, 32, 16].forEach((q, k) => s.circle(x, y, q, { fill: k % 2 ? 'paper' : 'pencil-w', stroke: 'pencil', w: 1 })); s.circle(x, y, 3, { fill: 'green' }); for (let k = 0; k < 14; k++) s.circle(x + b * 24 + gauss(r) * 10 * w, y - b * 18 + gauss(r) * 10 * w, 3, { fill: 'blue', o: .85 }); s.text(x, 154, t, { a: 'm', bold: 1 }); });
});
