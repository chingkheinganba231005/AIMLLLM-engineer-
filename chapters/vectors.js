const plane = (f, h = 280) => { const s = f.svg(h), O = [180, h / 2], U = 20, X = v => O[0] + v * U, Y = v => O[1] - v * U; s.line(0, O[1], 360, O[1], { stroke: 'pencil', w: 1 }); s.line(O[0], 0, O[0], h, { stroke: 'pencil', w: 1 });
  const snap = (x, y) => [Math.max(-8, Math.min(8, Math.round((x - O[0]) / U * 2) / 2)), Math.max(-6.5, Math.min(6.5, Math.round((O[1] - y) / U * 2) / 2))]; return { s, X, Y, snap, U }; };
fig('add', f => {
  const { s, X, Y, snap } = plane(f), v = [[4, 1], [1, 3]], g = s.g(), P = ['blue', 'amber'];
  const h = v.map((a, i) => f.drag(s.circle(0, 0, 13, { fill: P[i], o: .25 }), (x, y) => { v[i] = snap(x, y); draw(); }, { where: () => [X(v[i][0]), Y(v[i][1])], step: 10 }));
  const draw = () => { const [a, b] = v, c = [a[0] + b[0], a[1] + b[1]]; g.clear();
    g.line(X(a[0]), Y(a[1]), X(c[0]), Y(c[1]), { stroke: 'amber', dash: '4 4' }); g.line(X(b[0]), Y(b[1]), X(c[0]), Y(c[1]), { stroke: 'blue', dash: '4 4' });
    g.arrow(X(0), Y(0), X(c[0]), Y(c[1]), { stroke: 'green', w: 2.5 }); v.forEach((q, i) => { g.arrow(X(0), Y(0), X(q[0]), Y(q[1]), { stroke: P[i], w: 2.5 }); h[i].set({ cx: X(q[0]), cy: Y(q[1]) }); });
    f.note(`[${a.join(', ')}] + [${b.join(', ')}] = <strong>[${c.join(', ')}]</strong>`); }; draw();
});
fig('dot', f => {
  const { s, X, Y, snap } = plane(f), v = [[3, 4], [6, 1]], g = s.g(), P = ['blue', 'violet'];
  const h = v.map((a, i) => f.drag(s.circle(0, 0, 13, { fill: P[i], o: .25 }), (x, y) => { v[i] = snap(x, y); draw(); }, { where: () => [X(v[i][0]), Y(v[i][1])], step: 10 }));
  const draw = () => { const [a, b] = v, d = a[0] * b[0] + a[1] * b[1], lb = b[0] ** 2 + b[1] ** 2, la = Math.hypot(...a); g.clear();
    if (lb) { const k = d / lb, p = [k * b[0], k * b[1]]; g.line(X(a[0]), Y(a[1]), X(p[0]), Y(p[1]), { stroke: 'pencil', dash: '3 4', w: 1.2 }); g.line(X(0), Y(0), X(p[0]), Y(p[1]), { stroke: 'amber', w: 7, o: .55 }); }
    v.forEach((q, i) => { g.arrow(X(0), Y(0), X(q[0]), Y(q[1]), { stroke: P[i], w: 2.5 }); h[i].set({ cx: X(q[0]), cy: Y(q[1]) }); });
    const c = la && lb ? d / la / Math.sqrt(lb) : 0; f.note(`Dot product <strong>${fmt(d, 1)}</strong>, cosine <strong>${fmt(c)}</strong>. ${Math.abs(c) < .05 ? 'They stand at a right angle.' : c > .95 ? 'They point almost the same way.' : c < -.95 ? 'They point in opposite directions.' : c > 0 ? 'They partly agree.' : 'They partly disagree.'}`); }; draw();
});
