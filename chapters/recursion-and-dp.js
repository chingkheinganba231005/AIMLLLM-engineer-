fig('calltree', f => {
  const s = f.svg(230), g = s.g();
  const draw = n => {
    g.clear(); const pos = []; let x = 0, calls = 0, again = 0; const seen = new Set();
    const go = (k, d) => { calls++; const rep = seen.has(k); if (rep) again++; const me = { k, d, rep, kids: [] }; if (k > 2) { me.kids = [go(k - 1, d + 1), go(k - 2, d + 1)]; me.x = (me.kids[0].x + me.kids[1].x) / 2; } else me.x = x++; seen.add(k); pos.push(me); return me; };
    go(n, 0); const W = 336 / Math.max(1, x), r = Math.min(13, W * .62 + 3), X = p => 12 + W * (p.x + .5), Y = p => 24 + p.d * (190 / (n - 2 || 1));
    pos.forEach(p => p.kids.forEach(q => g.line(X(p), Y(p), X(q), Y(q), { stroke: 'pencil', w: 1 })));
    pos.forEach(p => { g.circle(X(p), Y(p), r, { fill: p.rep ? 'amber-w' : 'blue-w', stroke: p.rep ? 'amber' : 'blue', w: 1.3 }); g.text(X(p), Y(p) + r * .35, p.k, { a: 'm', size: Math.max(7, r) }); });
    f.note(`${calls} calls, and ${again} of them ask something that was already known.`);
  };
  f.slider('number of steps on the staircase', { min: 3, max: 8, step: 1, value: 6 }, draw); draw(6);
});
fig('editdistance', f => {
  const s = f.svg(300), g = s.g(); let A = 'kitten', B = 'sitting';
  const draw = () => {
    g.clear(); const a = A.slice(0, 8), b = B.slice(0, 9), T = [...Array(a.length + 1)].map((_, i) => [...Array(b.length + 1)].map((_, j) => i + j));
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) T[i][j] = a[i - 1] === b[j - 1] ? T[i - 1][j - 1] : 1 + Math.min(T[i - 1][j - 1], T[i - 1][j], T[i][j - 1]);
    const path = new Set(); let i = a.length, j = b.length; const did = [];
    while (i || j) { path.add(i + ',' + j); if (i && j && a[i - 1] === b[j - 1]) { i--; j--; } else if (i && j && T[i][j] === T[i - 1][j - 1] + 1) { did.unshift(`change ${a[i - 1]} to ${b[j - 1]}`); i--; j--; } else if (i && T[i][j] === T[i - 1][j] + 1) { did.unshift(`remove ${a[i - 1]}`); i--; } else { did.unshift(`add ${b[j - 1]}`); j--; } }
    path.add('0,0'); const c = 30, x0 = 180 - (b.length + 2) * c / 2, y0 = 8;
    [...b].forEach((ch, k) => g.text(x0 + (k + 2.5) * c, y0 + 21, ch, { a: 'm', bold: 1, size: 15, fill: 'blue' })); [...a].forEach((ch, k) => g.text(x0 + c / 2, y0 + (k + 2) * c + 21, ch, { a: 'm', bold: 1, size: 15, fill: 'blue' }));
    T.forEach((r, i) => r.forEach((v, j) => { const on = path.has(i + ',' + j), end = i === a.length && j === b.length; g.box(x0 + (j + 1) * c, y0 + (i + 1) * c, c, c, v, { r: 0, w: 1, stroke: 'pencil', fill: end ? 'green-w' : on ? 'amber-w' : 'paper', bold: on }); }));
    f.note(`The distance is <strong>${T[a.length][b.length]}</strong>${did.length ? ': ' + did.join(', ') : ', because the words are the same'}.`);
  };
  const clean = v => v.toLowerCase().replace(/[^\p{L}]/gu, '');
  f.field(A, v => { A = clean(v); draw(); }, 'First word'); f.field(B, v => { B = clean(v); draw(); }, 'Second word');
});
