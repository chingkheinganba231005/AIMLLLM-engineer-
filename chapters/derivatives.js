fig('secant', f => {
  const s = f.svg(270), p = f.plot(s, { x: [0, 5], y: [0, 10], box: [34, 16, 306, 220], xt: 5, yt: 5 }), g = x => .5 * x * x + .4, X = 1.6, tan = X;
  p.fn(g, { w: 2.8 }); const l = p.fn(x => x, { stroke: 'red', w: 2.2 }), a = p.seg(0, 0, 0, 0, { stroke: 'pencil', dash: '3 3' }), b = p.seg(0, 0, 0, 0, { stroke: 'pencil', dash: '3 3' }), d2 = p.dot(3, g(3), { r: 6, fill: 'red' }); p.dot(X, g(X), { r: 6 });
  const t = s.text(0, 0, 'h', { size: 12, fill: 'pencil', a: 'm' });
  const draw = h => { const m = (g(X + h) - g(X)) / h; l.to(x => g(X) + m * (x - X)); a.to(X, g(X), X + h, g(X)); b.to(X + h, g(X), X + h, g(X + h)); d2.to(X + h, g(X + h)); t.set({ x: p.X(X + h / 2), y: p.Y(g(X)) + 15 }).show(h > .25); f.note(`h = ${fmt(h)}, and the slope of the red line is <strong>${fmt(m, 3)}</strong>. ${h < .03 ? `The slope of the curve itself is ${fmt(tan, 1)}.` : ''}`); };
  f.slider('distance h between the two points', { min: .01, max: 2.6, step: .01, value: 2.2, show: v => fmt(v) }, draw); draw(2.2);
});
fig('slope', f => {
  const s = f.svg(330), F = [['x\u00b2', x => x * x / 2, x => x, 'half of x\u00b2'], ['sine', x => 2 * Math.sin(x), x => 2 * Math.cos(x)], ['e\u02e3', x => Math.exp(x) - 0, x => Math.exp(x)], ['sigmoid', x => 4 / (1 + Math.exp(-2 * x)) - 2, x => { const q = 1 / (1 + Math.exp(-2 * x)); return 8 * q * (1 - q); }]];
  const o = { x: [-3, 3], y: [-3, 3], xt: [-2, -1, 1, 2], yt: [-2, 2] }, p = f.plot(s, { ...o, box: [30, 14, 300, 140] }), q = f.plot(s, { ...o, box: [30, 180, 300, 140] });
  s.text(328, 150, 'the function', { size: 12, fill: 'pencil', a: 'e' }); s.text(34, 192, 'its derivative', { size: 12, fill: 'pencil' });
  const c1 = p.fn(x => x, { w: 2.5 }), c2 = q.fn(x => x, { stroke: 'red', w: 2.5 }), l = p.seg(0, 0, 0, 0, { stroke: 'red', w: 2.5 }), v = s.line(0, 14, 0, 320, { stroke: 'pencil', w: 1, dash: '3 4' }), d1 = p.dot(0, 0, { r: 6 }), d2 = q.dot(0, 0, { r: 6, fill: 'red' }); let k = 0;
  const draw = () => { const x = sl.value, [, g, h] = F[k], m = h(x), w = .9 / Math.hypot(1, m); c1.to(g); c2.to(h); l.to(x - w, g(x) - m * w, x + w, g(x) + m * w); d1.to(x, g(x)); d2.to(x, m); v.set({ x1: p.X(x), x2: p.X(x) }); f.note(`At this place the slope is <strong>${fmt(m)}</strong>, so the curve is ${Math.abs(m) < .06 ? 'flat' : m > 0 ? 'going up' : 'going down'}.`); };
  const sl = f.slider('move the point', { min: -2.4, max: 2.4, step: .02, value: -1, show: v => fmt(v) }, draw); f.pick(['bowl', 'wave', 'e\u02e3', 'sigmoid'], i => { k = i; draw(); });
});
