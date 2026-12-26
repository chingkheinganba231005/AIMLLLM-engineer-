fig('cross', f => {
  const s = f.svg(280), p = f.plot(s, { x: [0, 12], y: [0, 12], box: [34, 16, 306, 226], xt: 6, yt: 6, xl: 'price of a coffee', yl: 'price of a cake' });
  p.fn(x => 11 - 2 * x, { stroke: 'blue', w: 2.5 }); const l = p.fn(x => x, { stroke: 'amber', w: 2.5 }), d = p.dot(4, 3, { fill: 'green', r: 6 });
  const draw = () => { const m = a.value, n = b.value, t = c.value; l.to(x => (t - m * x) / n); const D = 2 * n - m, bad = Math.abs(D) < 1e-9, X = (11 * n - t) / D, Y = (2 * t - 11 * m) / D, on = !bad && X >= 0 && X <= 12 && Y >= 0 && Y <= 12; d.show(on); if (on) d.to(X, Y);
    f.note(`Second bill: ${m} coffee${m > 1 ? 's' : ''} and ${n} cake${n > 1 ? 's' : ''} cost ${t}. ${bad ? (Math.abs(t - 11 * n) < 1e-9 ? 'This is the first bill again, so every point on the line is an answer.' : 'The lines are parallel, and there is no answer.') : `They meet at coffee = ${+fmt(X)}, cake = ${+fmt(Y)}${on ? '' : ', which is outside the picture and makes no sense as a price'}.`}`); };
  const a = f.slider('coffees on the second bill', { min: 1, max: 6, step: 1, value: 1 }, draw), b = f.slider('cakes on the second bill', { min: 1, max: 4, step: 1, value: 3 }, draw), c = f.slider('total of the second bill', { min: 4, max: 33, step: 1, value: 13 }, draw); draw();
});
fig('area', f => {
  const s = f.svg(260), O = [150, 180], U = 40, g = s.g(), P = ['blue', 'violet'], v = [[2, .5], [.5, 1.5]], pt = p => [O[0] + p[0] * U, O[1] - p[1] * U];
  s.line(0, O[1], 360, O[1], { stroke: 'pencil', w: 1 }); s.line(O[0], 0, O[0], 260, { stroke: 'pencil', w: 1 });
  const h = v.map((_, i) => f.drag(s.circle(0, 0, 14, { fill: P[i], o: .22 }), (x, y) => { v[i] = [Math.max(-3.5, Math.min(5, Math.round((x - O[0]) / U * 2) / 2)), Math.max(-1.5, Math.min(4, Math.round((O[1] - y) / U * 2) / 2))]; draw(); }, { where: () => pt(v[i]), step: 20 }));
  const draw = () => { g.clear(); const [a, b] = v, D = a[0] * b[1] - a[1] * b[0]; g.poly([O, pt(a), pt([a[0] + b[0], a[1] + b[1]]), pt(b)], { fill: D < 0 ? 'red-w' : 'green-w', stroke: D < 0 ? 'red' : 'green', w: 1.2 }); v.forEach((q, i) => { g.arrow(...O, ...pt(q), { stroke: P[i], w: 3 }); h[i].set({ cx: pt(q)[0], cy: pt(q)[1] }); });
    f.note(`Determinant: ${a[0]} \u00d7 ${b[1]} \u2212 ${b[0]} \u00d7 ${a[1]} = <strong>${+fmt(D)}</strong>. ${D === 0 ? 'The box is flat, so this matrix has no inverse.' : D < 0 ? 'The sign shows that the plane was turned over.' : ''}`); }; draw();
});
