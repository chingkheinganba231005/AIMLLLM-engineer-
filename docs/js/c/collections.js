fig('slice', f => {
  const s = f.svg(170), v = [72, 65, 90, 48, 81], x0 = 40, W = 56;
  const cells = v.map((n, i) => s.box(x0 + i * W, 50, W, 44, n, { size: 18, r: 0, stroke: 'blue' }));
  const nums = [0, 1, 2, 3, 4, 5].map(i => { s.line(x0 + i * W, 94, x0 + i * W, 104, { stroke: 'pencil' }); return s.text(x0 + i * W, 120, i, { a: 'm', size: 14 }); });
  const cut = [0, 1].map(() => s.line(0, 34, 0, 104, { stroke: 'red', w: 2.5 }));
  const t = s.text(180, 152, '', { a: 'm', mono: 1, size: 14, bold: 1 });
  const draw = () => {
    const i = a.value, j = b.value;
    cells.forEach((c, k) => c.shape.set({ fill: k >= i && k < j ? 'blue-w' : 'paper' }));
    nums.forEach((n, k) => n.set({ fill: k === i || k === j ? 'red' : 'pencil', bold: k === i || k === j }));
    [i, j].forEach((k, q) => cut[q].set({ x1: x0 + k * W, x2: x0 + k * W }));
    t.write(`marks[${i}:${j}]  is  [${v.slice(i, j).join(', ')}]`);
  };
  const a = f.slider('start', { min: 0, max: 5, step: 1, value: 1 }, draw), b = f.slider('stop', { min: 0, max: 5, step: 1, value: 4 }, draw);
  draw();
});
