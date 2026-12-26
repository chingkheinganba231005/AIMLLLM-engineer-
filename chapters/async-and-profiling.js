fig('waiter', f => {
  const s = f.svg(210), W = [18, 60, 14], U = 320 / 372, y = i => 24 + i * 38;
  for (let i = 0; i < 4; i++) s.text(14, y(i) + 17, 'ABCD'[i], { bold: 1 }); s.line(30, 180, 350, 180, { stroke: 'pencil' }); s.text(350, 198, 'time', { a: 'e', size: 12, fill: 'pencil' });
  const bars = [0, 1, 2, 3].map(i => W.map((w, k) => s.rect(30, y(i), w * U, 24, { fill: k === 1 ? 'blue-w' : 'blue', stroke: 'blue', w: 1 }))), end = s.line(0, 16, 0, 180, { stroke: 'green', w: 2, dash: '4 4' });
  let cur = [0, 0, 0, 0];
  const at = st => { let m = 0; st.forEach((a, i) => { let x = 30 + a[0] * U; bars[i].forEach((b, k) => { const xx = 30 + a[k] * U; b.set({ x: xx, width: Math.max(0, (k < 2 ? a[k + 1] - a[k] : W[2]) * U) }); }); m = Math.max(m, a[2] + W[2]); }); end.set({ x1: 30 + m * U, x2: 30 + m * U }); return m; };
  const seq = [0, 1, 2, 3].map(i => [i * 92, i * 92 + 18, i * 92 + 78]), tog = [[0, 18, 78], [18, 36, 96], [36, 54, 114], [54, 72, 132]]; let now = seq;
  f.pick(['One by one', 'Async'], k => { const a = now, b = k ? tog : seq; now = b; f.tween(k || a !== b ? 700 : 0, t => at(a.map((r, i) => r.map((v, j) => v + (b[i][j] - v) * t)))); f.note(k ? 'While one request waits, the next one is sent. The pieces of work still happen one at a time.' : 'Each request has to be finished before the next one begins.'); });
});
fig('amdahl', f => {
  const s = f.svg(270), p = f.plot(s, { x: [1, 1024], y: [0, 32], log: 'x', box: [36, 24, 308, 200], xt: [1, 4, 16, 64, 256, 1024], yt: [8, 16, 24, 32], xl: 'number of workers', yl: 'times faster' });
  p.fn(n => n, { stroke: 'pencil', w: 1.2, dash: '4 4' }); const c = p.fn(n => n, { stroke: 'blue', w: 2.5 }), l = p.seg(1, 0, 1024, 0, { stroke: 'red', dash: '4 4' }); s.text(160, 40, 'perfect sharing', { size: 12, fill: 'pencil', a: 'e' });
  const draw = v => { const q = v / 100, g = n => 1 / (1 - q + q / n), top = 1 / (1 - q); c.to(g); l.to(1, Math.min(40, top), 1024, Math.min(40, top)); f.note(`With 8 workers the job is <strong>${g(8).toFixed(1)}</strong> times faster, with 64 it is <strong>${g(64).toFixed(1)}</strong>, and it can never pass <strong>${top.toFixed(top < 10 ? 1 : 0)}</strong>.`); };
  f.slider('part of the work that can be shared', { min: 50, max: 99, step: 1, value: 90, show: v => v + '%' }, draw); draw(90);
});
