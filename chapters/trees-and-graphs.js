fig('bst', f => {
  const s = f.svg(250), g = s.g(); let root = null, count = 0, hot = [];
  const add = v => { const n = { v, l: null, r: null }; hot = []; if (!root) { root = n; count = 1; hot = [v]; return ['']; } let p = root; const way = []; for (;;) { hot.push(p.v); if (v === p.v) return null; const side = v < p.v ? 'l' : 'r'; way.push(side === 'l' ? 'left' : 'right'); if (!p[side]) { p[side] = n; count++; hot.push(v); return way; } p = p[side]; } };
  const draw = () => {
    g.clear(); let x = 0, deep = 0; const all = []; const go = (n, d) => { if (!n) return; go(n.l, d + 1); n.x = x++; n.d = d; deep = Math.max(deep, d); all.push(n); go(n.r, d + 1); }; go(root, 0);
    const W = Math.min(40, 330 / Math.max(1, x)), H = Math.min(46, 200 / Math.max(1, deep)), X = n => 180 + (n.x - (x - 1) / 2) * W, Y = n => 24 + n.d * H;
    all.forEach(n => ['l', 'r'].forEach(k => n[k] && g.line(X(n), Y(n), X(n[k]), Y(n[k]), { stroke: 'pencil' })));
    all.forEach(n => { const on = hot.includes(n.v), last = n.v === hot.at(-1); g.circle(X(n), Y(n), 14, { fill: last ? 'green-w' : on ? 'amber-w' : 'blue-w', stroke: last ? 'green' : on ? 'amber' : 'blue', w: 1.5 }); g.text(X(n), Y(n) + 4.5, n.v, { a: 'm', size: 12.5, bold: 1 }); });
    return deep + 1;
  };
  [50, 30, 70, 20, 40, 80].forEach(add); hot = []; draw();
  const inp = f.field('60', () => {}, 'A number to add'); inp.inputMode = 'numeric';
  const go = () => { const v = parseInt(inp.value, 10); if (!(v >= 0 && v < 1000)) return f.note('Please type a whole number below 1000.'); if (count > 14) return f.note('The picture is full. Start again to add more.'); const w = add(v), d = draw(); f.note(!w ? `${v} is already in the tree.` : w[0] ? `${v} went ${w.join(', then ')}. The tree has ${d} levels for ${count} numbers.` : `${v} is the root.`); };
  f.button('Add', go); f.button('Start again', () => { root = null; count = 0; hot = []; draw(); f.note('The tree is empty.'); }); inp.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
  f.note('A tree with six numbers.');
});
fig('maze', f => {
  const M = ['S...#....', '.##.#.##.', '.#.....#.', '.#.###.#.', '...#...#G', '.#.#.###.', '.#.......'], R = M.length, C = M[0].length, c = 36, x0 = 18, s = f.svg(R * c + 20);
  const cell = M.map((r, i) => [...r].map((t, j) => { const b = s.box(x0 + j * c, 10 + i * c, c, c, '', { r: 0, w: 1, stroke: 'square', size: 13, fill: t === '#' ? 'pencil' : t === 'S' ? 'blue-w' : t === 'G' ? 'green-w' : 'paper' }); return b; }));
  const path = s.path('', { stroke: 'green', w: 14, o: .3 }); let run, kind = 1;
  const plan = () => { const from = { '0,0': null }, wait = [[0, 0]], seq = []; while (wait.length) { const [r, q] = kind ? wait.shift() : wait.pop(); if (seq.some(([a, b]) => a === r && b === q)) continue; seq.push([r, q]); if (M[r][q] === 'G') { const p = []; let k = r + ',' + q; while (k) { p.push(k.split(',').map(Number)); k = from[k]; } return [seq, p.reverse()]; }
      for (const [a, b] of [[r - 1, q], [r, q - 1], [r + 1, q], [r, q + 1]]) if (M[a]?.[b] && M[a][b] !== '#' && !((a + ',' + b) in from)) { from[a + ',' + b] = r + ',' + q; wait.push([a, b]); } } };
  const reset = () => { run && run.stop(); path.set({ d: 'M0 0' }); cell.flat().forEach((b, i) => { const t = M[i / C | 0][i % C]; b.label.write(''); b.shape.set({ fill: t === '#' ? 'pencil' : t === 'S' ? 'blue-w' : t === 'G' ? 'green-w' : 'paper' }); }); f.note('Press Explore to begin.'); };
  f.pick(['Breadth first', 'Depth first'], k => { kind = 1 - k; reset(); });
  f.button('Explore', () => { reset(); const [seq, p] = plan(); let i = 0, t0 = 0; const one = () => { const [r, q] = seq[i++]; cell[r][q].label.write(i); if (!'SG'.includes(M[r][q])) cell[r][q].shape.set({ fill: 'amber-w' }); if (i === seq.length) { path.set({ d: 'M' + p.map(([a, b]) => `${x0 + b * c + c / 2} ${10 + a * c + c / 2}`).join('L') }); f.note(`Visited ${seq.length} places. The path has <strong>${p.length - 1} steps</strong>.`); return false; } f.note(`Visited ${i} places.`); };
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { while (one() !== false); return; } run = f.loop((d, t) => { if (t - t0 < .09) return; t0 = t; return one(); }); });
});
