fig('axis', f => {
  const s = f.svg(240), T = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], c = 40, x0 = 50, y0 = 24, g = s.g(); let run;
  f.pick(['axis=0', 'axis=1'], a => { run && run.stop(); run = f.tween(1100, t => { g.clear(); T.forEach((r, i) => r.forEach((v, j) => { const x = x0 + j * c + (a ? (4.6 - j) * c * t : 0), y = y0 + i * c + (a ? 0 : (3.5 - i) * c * t); g.box(x0 + j * c, y0 + i * c, c, c, v, { r: 0, w: 1, stroke: 'pencil', o: 1 }); g.rect(x, y, c, c, { fill: 'blue-w', stroke: 'blue', w: 1, o: .5 }); }));
      if (t > .97) { if (a) T.forEach((r, i) => g.box(x0 + 4.6 * c, y0 + i * c, c, c, r.reduce((p, q) => p + q), { r: 0, stroke: 'green', fill: 'green-w', bold: 1 })); else T[0].forEach((_, j) => g.box(x0 + j * c, y0 + 3.5 * c, c, c, T[0][j] + T[1][j] + T[2][j], { r: 0, stroke: 'green', fill: 'green-w', bold: 1 })); } });
    f.note(a ? 'The shape goes from (3, <strong>4</strong>) to (3,). The columns have been added together.' : 'The shape goes from (<strong>3</strong>, 4) to (4,). The rows have been added together.'); });
});
fig('broadcast', f => {
  const s = f.svg(200), g = s.g(), c = 26, A = [[10, 10, 10, 10], [20, 20, 20, 20], [30, 30, 30, 30]];
  const grid = (M, x, y, col, ghost) => M.forEach((r, i) => r.forEach((v, j) => g.box(x + j * c, y + i * c, c, c, v, { r: 0, w: 1, size: 11, stroke: col, fill: ghost && ghost(i, j) ? 'paper' : col + '-w', dash: ghost && ghost(i, j) ? '3 3' : null })));
  f.pick(['(3, 4) + (4,)', '(3, 4) + (3, 1)', '(3, 4) + (3,)'], k => { g.clear(); grid(A, 8, 50, 'blue'); g.text(121, 93, '+', { size: 18, a: 'm' }); g.text(243, 93, '=', { size: 18, a: 'm' });
    if (k < 2) { const B = A.map((_, i) => [0, 1, 2, 3].map(j => (k ? i + 1 : j + 1))); grid(B, 130, 50, 'amber', (i, j) => (k ? j > 0 : i > 0)); grid(A.map((r, i) => r.map((v, j) => v + B[i][j])), 252, 50, 'green'); f.note(k ? 'The single column is stretched to the right.' : 'The single row is stretched downwards. Dashed boxes are the copies.'); }
    else { grid([[1, 2, 3]], 130, 50, 'amber'); g.text(300, 93, 'error', { a: 'm', fill: 'red', bold: 1, size: 16 }); g.text(130, 104, 'three values,\nfour columns', { size: 12, fill: 'red' }); f.note('Aligned on the right, 3 stands under 4. They differ, and neither of them is 1.'); } });
});
