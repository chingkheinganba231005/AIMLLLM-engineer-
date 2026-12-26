fig('walk', f => {
  const s = f.svg(260), p = f.plot(s, { x: [-4, 4], y: [0, 8.4], box: [24, 24, 312, 196], xt: [-4, -2, 0, 2, 4], yt: 0, xl: 'the unknown', yl: 'loss' }), L = x => .5 * x * x, G = x => x;
  p.fn(L, { w: 2.5 }); const g = p.layer(), d = p.dot(0, 0, { r: 7, fill: 'amber' }); let x = -3.4, n = 0;
  const draw = () => { d.to(Math.max(-4, Math.min(4, x)), Math.min(8.4, L(x))); };
  const say = t => f.note(t || `After ${n} step${n === 1 ? '' : 's'} the loss is <strong>${L(x) > 1e4 ? L(x).toExponential(1) : fmt(L(x), 4)}</strong>.`);
  const step = () => { const y = x - r.value * G(x); if (Math.abs(x) < 6) g.arrow(p.X(x), p.Y(L(x)), p.X(y), p.Y(L(y)), { stroke: 'red', w: 1.5, head: 6 }); x = y; n++; draw(); say(Math.abs(x) > 4 ? `After ${n} steps the point has left the picture. The loss is ${L(x) > 1e4 ? L(x).toExponential(1) : fmt(L(x), 1)} and growing.` : ''); };
  const again = () => { x = -3.4; n = 0; g.clear(); draw(); say('Start on the left side of the valley.'); };
  const r = f.slider('learning rate', { min: .02, max: 2.3, step: .02, value: .3, show: v => fmt(v) }, again); f.button('Take a step', step); f.button('Start again', again); again();
});
const bowl = (f, a, b, h) => { const s = f.svg(h), O = [180, h / 2], U = 34; for (let k = 7; k > 0; k--) s.add('ellipse', { cx: O[0], cy: O[1], rx: k * U * .8 / Math.sqrt(a), ry: k * U * .8 / Math.sqrt(b), fill: mix('blue', .05 + (7 - k) * .055), stroke: 'blue', w: .7 }); s.circle(...O, 3, { fill: 'ink' }); return { s, X: x => O[0] + x * U, Y: y => O[1] - y * U }; };
fig('noisy', f => {
  const { s, X, Y } = bowl(f, 1, 1, 260), A = s.path('M0 0', { stroke: 'green', w: 2.5 }), B = s.path('M0 0', { stroke: 'red', w: 2 }), da = s.circle(0, 0, 5, { fill: 'green' }), db = s.circle(0, 0, 5, { fill: 'red' }); s.text(12, 232, 'all the data', { fill: 'green', bold: 1, size: 12 }); s.text(12, 250, 'small batches', { fill: 'red', bold: 1, size: 12 });
  let seed = 3, run; const go = () => { run && run.stop(); const r = rand(seed++), a = [[-4.4, 2.8]], b = [[-4.4, 2.8]]; for (let i = 0; i < 46; i++) { const [x, y] = a.at(-1), [u, v] = b.at(-1); a.push([x * .92, y * .92]); b.push([u * .92 + gauss(r) * .3, v * .92 + gauss(r) * .3]); }
    run = f.tween(3200, t => { const n = Math.max(1, Math.round(t * 46)), P = q => 'M' + q.slice(0, n + 1).map(([x, y]) => X(x).toFixed(1) + ' ' + Y(y).toFixed(1)).join('L'); A.set({ d: P(a) }); B.set({ d: P(b) }); da.set({ cx: X(a[n][0]), cy: Y(a[n][1]) }); db.set({ cx: X(b[n][0]), cy: Y(b[n][1]) }); }); };
  f.button('Walk again', go); go();
});
fig('ditch', f => {
  const { s, X, Y } = bowl(f, .35, 7, 240), P = s.path('M0 0', { stroke: 'red', w: 2 }), dots = s.g(), a = .35, b = 7;
  const draw = () => { let x = -4.9, y = 1.6, u = 0, v = 0; const q = [[x, y]]; let n = 0; while (n < 400 && Math.hypot(x, y) > .12) { u = m.value * u + a * x; v = m.value * v + b * y; x -= r.value * u; y -= r.value * v; n++; if (Math.abs(y) > 9 || Math.abs(x) > 30) break; q.push([x, y]); }
    P.set({ d: 'M' + q.map(([x, y]) => X(x).toFixed(1) + ' ' + Y(y).toFixed(1)).join('L') }); dots.clear(); q.slice(0, 80).forEach(([x, y]) => dots.circle(X(x), Y(y), 2.4, { fill: 'red' })); f.note(Math.abs(y) > 8 ? 'The steps are too large, and the path flies out of the valley.' : `It takes <strong>${n}</strong> steps to get close to the lowest point.`); };
  const r = f.slider('learning rate', { min: .02, max: .3, step: .01, value: .24, show: v => fmt(v) }, draw), m = f.slider('momentum', { min: 0, max: .95, step: .05, value: 0, show: v => fmt(v) }, draw); draw();
});
