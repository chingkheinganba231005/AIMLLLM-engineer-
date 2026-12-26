fig('line', f => {
  const s = f.svg(270), p = f.plot(s, { x: [-5, 5], y: [-6, 6], box: [30, 14, 300, 240], xt: [-4, -2, 2, 4], yt: [-4, -2, 2, 4] });
  const l = p.fn(x => x, { w: 3, stroke: 'amber' }), up = p.g.g(), d0 = p.dot(0, 0, { fill: 'blue', r: 6 });
  const draw = () => { const A = a.value, B = b.value; l.to(x => A * x + B); d0.to(0, B); up.clear();
    if (Math.abs(A) > .2 && Math.abs(B + A) < 6) { up.line(p.X(0), p.Y(B), p.X(1), p.Y(B), { stroke: 'red', w: 2 }); up.line(p.X(1), p.Y(B), p.X(1), p.Y(B + A), { stroke: 'red', w: 2 }); up.text(p.X(1) + 6, p.Y(B + A / 2) + 4, fmt(A, 1), { fill: 'red', bold: 1, size: 12 }); up.text(p.X(.5), p.Y(B) + (A > 0 ? 14 : -5), '1', { a: 'm', fill: 'red', bold: 1, size: 12 }); }
    f.note(`f(x) = ${fmt(A, 1)}x ${B < 0 ? '\u2212' : '+'} ${fmt(Math.abs(B), 1)}. One step to the right changes the height by ${fmt(A, 1)}.`); };
  const a = f.slider('a, the slope', { min: -3, max: 3, step: .1, value: 1.5, show: v => fmt(v, 1) }, draw), b = f.slider('b, the height at x = 0', { min: -4, max: 4, step: .1, value: 1, show: v => fmt(v, 1) }, draw); draw();
});
fig('log', f => {
  const s = f.svg(150); s.text(20, 28, 'the number', { size: 12, fill: 'pencil' }); s.text(20, 96, 'its logarithm (how many tens)', { size: 12, fill: 'pencil' });
  const n = s.text(20, 58, '', { size: 24, bold: 1 }); s.line(20, 124, 340, 124, { stroke: 'pencil' }); for (let i = 0; i <= 9; i++) { s.line(20 + i * 35, 120, 20 + i * 35, 128, { stroke: 'pencil' }); s.text(20 + i * 35, 142, i, { a: 'm', size: 11, fill: 'pencil' }); }
  const d = s.circle(20, 124, 8, { fill: 'amber' });
  const say = x => x < 100 ? String(+x.toFixed(x < 10 ? 2 : 1)) : commas(x), draw = v => { const x = 10 ** v; n.write(say(x)); d.set({ cx: 20 + v * 35 }); f.note(Number.isInteger(v) ? v > 1 ? `${v} tens multiplied with each other make ${commas(x)}, so the logarithm of ${commas(x)} is ${v}.` : v ? 'The logarithm of 10 is 1.' : 'The logarithm of 1 is 0, because 10 to the power of 0 is 1.' : `The logarithm of ${say(x)} is about ${fmt(v, 2)}.`); };
  f.slider('move along', { min: 0, max: 9, step: .05, value: 3, show: v => fmt(v, 2) }, draw); draw(3);
});
