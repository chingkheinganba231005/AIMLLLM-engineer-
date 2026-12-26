fig('transform', f => {
  const s = f.svg(300), O = [180, 160], U = 36, X = (x, y) => O[0] + x * U, Y = (x, y) => O[1] - y * U, g = s.g();
  let c = [[1, 0], [0, 1]]; const P = ['blue', 'violet'], F = [[.25, .2], [.25, 1.8], [1.35, 1.8], [1.35, 1.45], [.65, 1.45], [.65, 1.15], [1.1, 1.15], [1.1, .8], [.65, .8], [.65, .2]];
  const m = (x, y) => [c[0][0] * x + c[1][0] * y, c[0][1] * x + c[1][1] * y], pt = p => [X(...p), Y(...p)];
  const h = [0, 1].map(i => f.drag(s.circle(0, 0, 14, { fill: P[i], o: .22 }), (x, y) => { c[i] = [Math.round((x - O[0]) / U * 4) / 4, Math.round((O[1] - y) / U * 4) / 4].map(v => Math.max(-4, Math.min(4, v))); draw(); }, { where: () => pt(c[i]), step: 9 }));
  const n = v => (Number.isInteger(v) ? v : fmt(v, 2).replace(/0$/, '')) + '';
  const draw = () => { g.clear(); for (let k = -9; k <= 9; k++) { g.line(...pt(m(k, -9)), ...pt(m(k, 9)), { stroke: 'pencil', w: k ? .7 : 1.3, o: .55 }); g.line(...pt(m(-9, k)), ...pt(m(9, k)), { stroke: 'pencil', w: k ? .7 : 1.3, o: .55 }); }
    g.poly(F.map(p => pt(m(...p))), { fill: 'amber-w', stroke: 'amber', w: 1.5, 'fill-opacity': .85 }); c.forEach((q, i) => { g.arrow(...O, ...pt(q), { stroke: P[i], w: 3 }); h[i].set({ cx: X(...q), cy: Y(...q) }); });
    f.note(`First column <strong>[${c[0].map(n).join(', ')}]</strong>, second column <strong>[${c[1].map(n).join(', ')}]</strong>`); };
  const to = t => { const a = c.map(v => [...v]); f.tween(600, k => { c = a.map((v, i) => v.map((q, j) => q + (t[i][j] - q) * k)); draw(); }); };
  f.pick(['Nothing', 'Stretch', 'Turn', 'Mirror', 'Slant', 'Squash'], i => to([[[1, 0], [0, 1]], [[2, 0], [0, .5]], [[.8, .6], [-.6, .8]], [[-1, 0], [0, 1]], [[1, 0], [1, 1]], [[1, .5], [2, 1]]][i])); draw();
});
fig('matmul', f => {
  const A = [[2, 1, 0], [1, 3, 2]], B = [[1, 4], [2, 0], [3, 1]], s = f.svg(210), g = s.g(), c = 32;
  const mat = (M, x, y, hi, col) => { M.forEach((r, i) => r.forEach((v, j) => { const on = hi(i, j); g.box(x + j * c, y + i * c, c, c, v, { r: 0, w: 1, stroke: on ? col : 'pencil', fill: on ? col + '-w' : 'paper', size: 16, bold: on }); })); };
  f.steps(4, k => { g.clear(); const r = k >> 1, q = k & 1; mat(A, 16, 56, i => i === r, 'blue'); mat(B, 146, 40, (i, j) => j === q, 'amber'); g.text(224, 94, '=', { size: 20 }); g.text(130, 94, '\u00b7', { size: 24, a: 'm' });
    const C = A.map(a => [0, 1].map(j => a.reduce((t, v, m) => t + v * B[m][j], 0))); mat(C.map((w, i) => w.map((v, j) => (i * 2 + j <= k ? v : ''))), 248, 56, (i, j) => i === r && j === q, 'green');
    g.text(64, 158, '2 \u00d7 3', { a: 'm', size: 12, fill: 'pencil' }); g.text(178, 158, '3 \u00d7 2', { a: 'm', size: 12, fill: 'pencil' }); g.text(280, 158, '2 \u00d7 2', { a: 'm', size: 12, fill: 'pencil' });
    g.text(180, 190, A[r].map((v, m) => `${v}\u00b7${B[m][q]}`).join(' + ') + ` = ${C[r][q]}`, { a: 'm', bold: 1, size: 15 }); f.note(`Row ${r + 1} of the first matrix and column ${q + 1} of the second.`); });
});
