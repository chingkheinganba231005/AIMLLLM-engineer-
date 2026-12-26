fig('search', f => {
  const s = f.svg(210), N = 31, at = i => 14 + i * 10.7; let t = 22, i = 0;
  s.text(14, 26, 'One after the other', { bold: 1 }); s.text(14, 118, 'Halving', { bold: 1 });
  const rows = [40, 132].map(y => Array.from({ length: N }, (_, k) => { const r = s.rect(at(k), y, 9, 34, { r: 2, stroke: 'pencil', w: 1, fill: 'paper' }); r.tap(() => { t = k; go(0); }, `Number ${k + 1}`); return r; }));
  const out = [s.text(14, 94, '', { size: 12, fill: 'pencil' }), s.text(14, 186, '', { size: 12, fill: 'pencil' })];
  const plan = () => { let a = 0, b = N - 1; const p = []; while (a <= b) { const m = a + b >> 1; p.push([a, b, m]); if (m === t) break; m < t ? a = m + 1 : b = m - 1; } return p; };
  const go = k => {
    i = k; const p = plan(), li = Math.min(i, t + 1), bi = Math.min(i, p.length);
    rows[0].forEach((r, q) => r.set({ fill: q === t && li > t ? 'green' : q < li ? (q === li - 1 ? 'amber' : 'pencil-w') : q === t ? 'green-w' : 'paper', stroke: q === t ? 'green' : 'pencil' }));
    const [a, b, m] = bi ? p[bi - 1] : [0, N - 1, -1], found = bi === p.length;
    rows[1].forEach((r, q) => r.set({ fill: q === t && found ? 'green' : q === m ? 'amber' : q < a || q > b ? 'pencil-w' : q === t ? 'green-w' : 'paper', stroke: q === t ? 'green' : 'pencil' }));
    out[0].write(li > t ? `found after ${t + 1} looks` : `${li} looks`); out[1].write(found ? `found after ${p.length} looks` : `${bi} looks, ${b - a + 1} boxes left`);
    next.textContent = li > t && found ? 'Start again' : 'Look once more';
  };
  const next = f.button('Look once more', () => (next.textContent === 'Start again' ? go(0) : go(i + 1))); f.button('Go to the end', () => go(N)); go(0);
});
fig('growth', f => {
  const s = f.svg(262), row = [['1', () => 1], ['log n', n => Math.log2(n)], ['n', n => n], ['n log n', n => n * Math.log2(n)], ['n\u00b2', n => n * n], ['2\u207f', n => (n > 1000 ? Infinity : 2 ** n)]];
  const say = t => (t < 1e-6 ? 'no time at all' : t < 1e-3 ? 'under a millisecond' : t < 1 ? `${Math.round(t * 1000)} milliseconds` : t < 100 ? `${t < 10 ? t.toFixed(1) : Math.round(t)} seconds` : t < 6000 ? `${Math.round(t / 60)} minutes` : t < 172800 ? `${Math.round(t / 3600)} hours` : t < 3.15e7 * 2 ? `${Math.round(t / 86400)} days` : t < 3.15e9 * 10 ? `${commas(t / 3.15e7)} years` : t < 4.3e17 ? 'thousands of years or more' : 'longer than the age of the universe');
  const items = row.map(([n], i) => { const y = 14 + i * 40; s.text(12, y + 19, `O(${n})`, { bold: 1 }); return { bar: s.rect(84, y, 0, 26, { r: 3, w: 1.2 }), t: s.text(92, y + 18, '', { size: 12.5 }) }; });
  const N = [10, 20, 50, 100, 1000, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9];
  const draw = k => { const n = N[k]; row.forEach(([, g], i) => { const t = g(n) / 1e8, w = Math.max(3, Math.min(264, (Math.log10(Math.min(t, 1e20)) + 8) / 18 * 264)), c = t < 1 ? 'green' : t < 3600 ? 'amber' : 'red'; items[i].bar.set({ width: w, fill: c + '-w', stroke: c }); items[i].t.write(say(t)).set({ x: w > 180 ? 92 : 92 + w }); }); };
  f.slider('n', { min: 0, max: 10, step: 1, value: 4, show: k => commas(N[k]) }, draw); draw(4);
});
fig('sorts', f => {
  const N = 24, W = 320 / N, r = rand(5), base = Array.from({ length: N }, (_, i) => i + 1).sort(() => r() - .5);
  const s = f.svg(200), bars = base.map((_, i) => s.rect(20 + i * W, 0, W - 2, 0, { r: 1.5 }));
  const rec = kind => {
    const a = [...base], out = [[[...a], -1, 0]]; let c = 0; const snap = i => out.push([[...a], i, c]);
    if (!kind) for (let i = 1; i < N; i++) for (let j = i; j > 0; j--) { c++; if (a[j - 1] > a[j]) { [a[j - 1], a[j]] = [a[j], a[j - 1]]; snap(j - 1); } else { snap(j); break; } }
    else { const ms = (l, h) => { if (h - l < 2) return; const m = l + h >> 1; ms(l, m); ms(m, h); const L = a.slice(l, m), H = a.slice(m, h); let k = l; while (L.length || H.length) { if (L.length && H.length) c++; const v = !H.length || (L.length && L[0] <= H[0]) ? L.shift() : H.shift(), rest = [...L, ...H]; a[k++] = v; rest.forEach((x, q) => { a[k + q] = x; }); snap(k - 1); } }; ms(0, N); }
    out.push([[...a], -2, c]); return out;
  };
  let run, seq, i, last = 0; const draw = () => { const [a, on, c] = seq[i]; bars.forEach((b, k) => { const h = a[k] * 6.6; b.set({ y: 180 - h, height: h, fill: on === -2 ? 'green' : k === on ? 'amber' : 'blue' }); }); f.note(`${c} comparisons${on === -2 ? '. Sorted.' : ' so far'}`); };
  f.pick(['Insertion sort', 'Merge sort'], k => { seq = rec(k); i = 0; if (run) run.stop(); draw(); });
  run = f.loop((dt, t) => { if (t - last < .045) return; last = t; if (i < seq.length - 1) { i++; draw(); } else return false; }, false);
  f.button('Sort', () => { if (i === seq.length - 1) i = 0; if (matchMedia('(prefers-reduced-motion: reduce)').matches) { i = seq.length - 1; draw(); } else run.start(); });
});
