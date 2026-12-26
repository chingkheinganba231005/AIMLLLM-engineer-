fig('limit', f => {
  const r = rand(12), mk = (n, m, s, y) => Array.from({ length: n }, () => [m + gauss(r) * s, r(), y]), A = [...mk(14, 112, 17, 0), ...mk(14, 156, 19, 1)], B = [...mk(20, 110, 18, 0), ...mk(20, 160, 20, 1)];
  const s = f.svg(210), X = v => 20 + (v - 60) / 160 * 320, g = s.g(); s.line(20, 170, 340, 170, { stroke: 'pencil' }); [60, 100, 140, 180, 220].forEach(v => { s.line(X(v), 170, X(v), 175, { stroke: 'pencil' }); s.text(X(v), 190, v, { a: 'm', size: 11, fill: 'pencil' }); }); s.text(340, 205, 'weight in grams', { a: 'e', size: 11, fill: 'pencil' });
  const L = s.line(0, 14, 0, 170, { stroke: 'ink', w: 2 }), l1 = s.text(0, 24, 'lemon', { a: 'e', size: 12, fill: 'violet', bold: 1 }), l2 = s.text(0, 24, 'orange', { size: 12, fill: 'amber', bold: 1 }); let test = false;
  const bad = (D, v) => D.filter(([w, , y]) => (w > v) !== !!y).length;
  const draw = () => { const v = a.value; L.set({ x1: X(v), x2: X(v) }); l1.set({ x: X(v) - 8 }); l2.set({ x: X(v) + 8 }); g.clear(); (test ? B : A).forEach(([w, q, y]) => { const wrong = (w > v) !== !!y; g.circle(X(Math.max(62, Math.min(218, w))), 44 + q * 112, 6, { fill: y ? 'amber' : 'violet', stroke: wrong ? 'red' : 'paper', w: wrong ? 3 : 1 }); });
    f.note(test ? `New fruit: <strong>${bad(B, v)} of 40</strong> are wrong. On the old fruit it was ${bad(A, v)} of 28.` : `<strong>${bad(A, v)} of 28</strong> are on the wrong side. They have a red ring.`); };
  const a = f.slider('limit', { min: 70, max: 210, step: 1, value: 95, show: v => v + ' g' }, draw), b = f.button('Try it on new fruit', () => { test = !test; b.textContent = test ? 'Back to the old fruit' : 'Try it on new fruit'; draw(); }); draw();
});
