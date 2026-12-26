fig('stackqueue', f => {
  const s = f.svg(240), g = s.g(), st = [], qu = []; let n = 0;
  s.text(90, 28, 'Stack', { a: 'm', bold: 1 }); s.text(250, 28, 'Queue', { a: 'm', bold: 1 });
  s.path('M50 44V204H130V44', { stroke: 'pencil' }); s.line(172, 90, 340, 90, { stroke: 'pencil' }); s.line(172, 130, 340, 130, { stroke: 'pencil' });
  s.text(172, 150, 'leaves here', { size: 12, fill: 'pencil' }); s.text(340, 150, 'joins here', { a: 'e', size: 12, fill: 'pencil' });
  const draw = () => {
    g.clear(); st.forEach((v, i) => g.box(56, 176 - i * 30, 68, 26, v, { stroke: 'blue', fill: 'blue-w', bold: 1 })); qu.forEach((v, i) => g.box(176 + i * 32, 95, 28, 30, v, { stroke: 'blue', fill: 'blue-w', bold: 1 }));
    add.disabled = st.length > 4; take.disabled = !st.length;
  };
  const add = f.button('Add one', () => { n++; st.push(n); qu.push(n); draw(); f.note(`${n} went to the top of the stack and to the end of the queue.`); });
  const take = f.button('Take one out', () => { const a = st.pop(), b = qu.shift(); draw(); f.note(`The stack gave back <strong>${a}</strong> and the queue gave back <strong>${b}</strong>.`); if (!st.length) n = 0; });
  [1, 2, 3].forEach(v => { st.push(v); qu.push(v); }); n = 3; draw(); f.note('Both hold 1, 2 and 3.');
});
fig('linked', f => {
  const s = f.svg(230), g = s.g();
  s.text(16, 26, 'List', { bold: 1 }); s.text(16, 118, 'Linked list', { bold: 1 });
  f.pick(['Before', 'After'], k => {
    g.clear(); const a = k ? ['rice', 'SALT', 'dal', 'oil'] : ['rice', 'dal', 'oil'];
    a.forEach((t, i) => { const nu = t === 'SALT', mv = k && i > 1; g.box(16 + i * 62, 36, 62, 34, t.toLowerCase(), { r: 0, stroke: nu ? 'green' : mv ? 'red' : 'blue', fill: nu ? 'green-w' : mv ? 'red-w' : 'blue-w' }); });
    if (k) g.text(140, 90, 'these had to move', { size: 12, fill: 'red' });
    const X = [16, 130, 244]; ['rice', 'dal', 'oil'].forEach((t, i) => g.box(X[i], 130, 62, 34, t, { stroke: 'blue', fill: 'blue-w' }));
    g.arrow(194, 147, 240, 147);
    if (!k) g.arrow(80, 147, 126, 147); else { g.box(73, 184, 62, 34, 'salt', { stroke: 'green', fill: 'green-w' }); g.arrow(54, 166, 84, 182, { stroke: 'green', w: 2 }); g.arrow(124, 182, 154, 167, { stroke: 'green', w: 2 }); g.text(150, 206, 'two arrows changed', { size: 12, fill: 'green' }); }
  });
});
fig('hash', f => {
  const s = f.svg(270), g = s.g(), B = Array.from({ length: 8 }, () => []);
  const h = w => [...w].reduce((a, c) => a + c.codePointAt(0), 0); let hot = -1;
  const draw = () => {
    g.clear(); B.forEach((b, i) => { const y = 12 + i * 31; g.box(12, y, 30, 26, i, { size: 12, fill: i === hot ? 'amber-w' : 'paper', stroke: i === hot ? 'amber' : 'pencil' }); b.slice(0, 4).forEach((w, k) => g.box(50 + k * 74, y, 70, 26, w, { size: 12, stroke: k ? 'red' : 'blue', fill: k ? 'red-w' : 'blue-w' })); });
  };
  const put = w => { const i = h(w) % 8; if (!B[i].includes(w)) B[i].push(w); hot = i; };
  ['Sana', 'Leima', 'Tomba'].forEach(put); hot = -1; draw();
  const inp = f.field('Chaoba', () => {}, 'A name to add');
  const add = () => { const w = inp.value.trim().slice(0, 9); if (!w) return; put(w); draw(); f.note(`The letters of ${w.replace(/</g, '&lt;')} add up to ${h(w)}. The remainder after dividing by 8 is ${h(w) % 8}, so it goes into bucket <strong>${h(w) % 8}</strong>.${B[hot].length > 1 ? ' That bucket was not empty, so this is a collision.' : ''}`); };
  f.button('Add', add); inp.addEventListener('keydown', e => { if (e.key === 'Enter') add(); }); f.note('Three names are already stored.');
});
