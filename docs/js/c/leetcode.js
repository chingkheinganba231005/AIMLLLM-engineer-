fig('warmer', f => {
  const T = [21, 19, 18, 20, 24, 23], s = f.svg(232), W = 40, x0 = 16, y0 = 168, h = t => (t - 14) * 12;
  const F = [{ day: -1, st: [], wait: {}, say: 'Six days with their temperatures. Nobody is waiting yet.' }];
  { const st = [], wait = {}; const put = (day, say, gone) => F.push({ day, st: [...st], wait: { ...wait }, say, gone });
    T.forEach((t, d) => { while (st.length && T[st.at(-1)] < t) { const e = st.pop(); wait[e] = d - e; put(d, `Day ${d + 1} has ${t} degrees, which is warmer than day ${e + 1}. So day ${e + 1} has waited ${d - e === 1 ? 'one day' : d - e + ' days'}, and it leaves the stack.`, e); } st.push(d); put(d, st.length > 1 ? `Day ${st.at(-2) + 1} was warmer, so day ${d + 1} sits down on top and waits.` : `The stack is empty, and day ${d + 1} sits down to wait.`); });
    F.push({ day: -1, st: [...st], wait: { ...wait }, say: 'The days that are left on the stack never see a warmer one. Their answer is 0.' }); }
  const bars = T.map((t, i) => { const b = s.rect(x0 + i * W, y0 - h(t), W - 8, h(t), { w: 1.6 }); s.text(x0 + i * W + W / 2 - 4, y0 - h(t) - 7, t + '°', { a: 'm', size: 13 }); return b; });
  const ans = T.map((_, i) => s.text(x0 + i * W + W / 2 - 4, 190, '', { a: 'm', size: 15, bold: 1, fill: 'green' }));
  s.text(x0, 212, 'days until a warmer one', { size: 12, fill: 'pencil' });
  s.path('M282 40V168H342V40', { stroke: 'pencil', w: 2 }); s.text(312, 188, 'the stack', { a: 'm', size: 12, fill: 'pencil' });
  const pile = s.g();
  f.steps(F.length, k => {
    const { day, st, wait, say, gone } = F[k], end = k === F.length - 1;
    bars.forEach((b, i) => b.set({ fill: i === gone ? 'green-w' : i === day ? 'blue-w' : st.includes(i) ? 'amber-w' : 'paper', stroke: i === gone ? 'green' : i === day ? 'blue' : st.includes(i) ? 'amber' : 'pencil' }));
    ans.forEach((a, i) => a.write(wait[i] ?? (end ? 0 : '')));
    pile.clear(); st.forEach((d, i) => pile.box(288, 138 - i * 30, 48, 26, `day ${d + 1}`, { fill: 'amber-w', stroke: 'amber', size: 12 }));
    f.note(say);
  });
});
fig('runners', f => {
  const s = f.svg(190), g = s.g(); let P, next, a, b, n, slow, fast;
  const lay = round => {
    g.clear(); P = round ? [[30, 95], [82, 95], [134, 95]] : Array.from({ length: 9 }, (_, i) => [24 + i * 39, 95]);
    if (round) for (let i = 0; i < 6; i++) { const t = Math.PI + i * Math.PI / 3; P.push([258 + 68 * Math.cos(t), 95 + 68 * Math.sin(t)]); }
    next = P.map((_, i) => i + 1); next[P.length - 1] = round ? 3 : null;
    next.forEach((j, i) => { if (j === null) return; const [x1, y1] = P[i], [x2, y2] = P[j], d = Math.hypot(x2 - x1, y2 - y1), u = (x2 - x1) / d, v = (y2 - y1) / d; g.arrow(x1 + u * 13, y1 + v * 13, x2 - u * 14, y2 - v * 14, { stroke: 'pencil', w: 1.6 }); });
    P.forEach(([x, y]) => g.circle(x, y, 12, { fill: 'paper', stroke: 'ink', w: 1.6 }));
    fast = g.circle(0, 0, 9.5, { fill: 'red', stroke: 'none' }); slow = g.circle(0, 0, 5.5, { fill: 'blue', stroke: 'paper', w: 2 });
    a = b = n = 0; put(); f.note('Both runners stand at the beginning.');
  };
  const put = () => { slow.set({ cx: P[a][0], cy: P[a][1] }); fast.set({ cx: P[b][0], cy: P[b][1] }); };
  const pick = f.pick(['a list with a circle', 'a straight list'], i => lay(i === 0));
  const go = f.button('One step', () => {
    if (go.textContent !== 'One step') { go.textContent = 'One step'; a = b = n = 0; put(); return f.note('Both runners stand at the beginning.'); }
    n++; a = next[a]; b = next[next[b]]; put();
    if (a === b) { f.note(`After ${n} steps they are on the same node. So the list goes round in a circle.`); go.textContent = 'Start again'; }
    else if (next[b] === null) { f.note(`After ${n} steps the red runner is at the end, and the blue one is in the middle. There is no circle.`); go.textContent = 'Start again'; }
    else f.note(`Step ${n}. The blue runner has moved by one node and the red one by two.`);
  });
  f.root.querySelectorAll('.pick button').forEach(x => x.addEventListener('click', () => { go.textContent = 'One step'; }));
});
fig('trie', f => {
  const words = ['rice', 'ride', 'rides', 'road', 'tea', 'ten'], s = f.svg(262), root = { kids: {}, name: '' };
  for (const w of words) { let n = root; for (const c of w) n = n.kids[c] ??= { kids: {}, name: n.name + c, up: n, c }; n.word = w; }
  let leaf = 0; const all = [];
  const place = (n, d) => { const k = Object.values(n.kids).map(c => place(c, d + 1)); n.x = k.length ? (k[0] + k.at(-1)) / 2 : 44 + 68 * leaf++; n.y = 24 + d * 43; all.push(n); return n.x; };
  place(root, 0);
  const lines = all.filter(n => n.up).map(n => [n, s.line(n.up.x, n.up.y, n.x, n.y, { stroke: 'pencil', w: 1.6 })]);
  const dots = all.map(n => [n, s.circle(n.x, n.y, 14, { w: 1.8 }), s.text(n.x, n.y + 5, n.c || '', { a: 'm', size: 15, mono: 1 }), s.text(n.x + 19, n.y + 5, n.word || '', { size: 12, fill: 'green' })]);
  f.steps(words.length, k => {
    const old = new Set(['']), now = new Set(['']);
    words.slice(0, k).forEach(w => [...w].forEach((_, i) => old.add(w.slice(0, i + 1)))); [...words[k]].forEach((_, i) => now.add(words[k].slice(0, i + 1)));
    const seen = n => old.has(n.name) || now.has(n.name), fresh = n => now.has(n.name) && !old.has(n.name);
    lines.forEach(([n, l]) => l.show(seen(n)).set({ stroke: fresh(n) ? 'amber' : now.has(n.name) ? 'blue' : 'pencil', w: now.has(n.name) ? 2.6 : 1.6 }));
    dots.forEach(([n, c, t, w]) => { c.show(seen(n)).set({ fill: fresh(n) ? 'amber-w' : now.has(n.name) ? 'blue-w' : 'paper', stroke: fresh(n) ? 'amber' : now.has(n.name) ? 'blue' : 'pencil' }); t.show(seen(n)); w.show(!!n.word && words.indexOf(n.word) <= k); });
    const add = [...now].filter(n => !old.has(n)).length, use = words[k].length - add;
    f.note(`Adding "${words[k]}". ${use ? `The first ${use === 1 ? 'letter is' : use + ' letters are'} there already, so only ${add === 1 ? 'one new node is' : add + ' new nodes are'} needed.` : 'All of its letters are new here.'}`);
  });
});
fig('groups', f => {
  const s = f.svg(200), names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'], P = names.map((_, i) => [48 + (i % 4) * 88, i < 4 ? 52 : 146]), pen = ['blue', 'amber', 'green', 'violet', 'red', 'blue', 'amber', 'green'];
  const arrows = s.g(); let to, first = null;
  const find = x => { while (to[x] !== x) x = to[x]; return x; };
  const C = P.map(([x, y], i) => { const g = s.g(); g.c = g.circle(x, y, 21, { w: 2 }); g.text(x, y + 6, names[i], { a: 'm', size: 17, bold: 1 }); return g.tap(() => tap(i), 'Guest ' + names[i]); });
  const draw = () => {
    arrows.clear();
    to.forEach((j, i) => { if (i === j) return; const [x1, y1] = P[i], [x2, y2] = P[j], flat = y1 === y2 && Math.abs(x1 - x2) > 90, d = Math.hypot(x2 - x1, y2 - y1), u = (x2 - x1) / d, v = (y2 - y1) / d; if (flat) { const up = y1 < 100 ? -1 : 1, m = (x1 + x2) / 2; arrows.path(`M${x1 + u * 12} ${y1 + up * 18}Q${m} ${y1 + up * 58} ${x2 - u * 14} ${y2 + up * 21}`, { stroke: 'ink', w: 1.8 }); arrows.circle(x2 - u * 14, y2 + up * 21, 4, { fill: 'ink' }); } else arrows.arrow(x1 + u * 21, y1 + v * 21, x2 - u * 23, y2 - v * 23, { stroke: 'ink', w: 1.8 }); });
    const size = to.map((_, i) => to.filter((_, k) => find(k) === find(i)).length);
    C.forEach((g, i) => { const p = size[i] > 1 ? pen[find(i)] : 'pencil'; g.c.set({ fill: i === first ? 'ink' : size[i] > 1 ? p + '-w' : 'paper', stroke: i === first ? 'ink' : p, w: to[i] === i && size[i] > 1 ? 4 : 2 }); g.el.querySelector('text').style.fill = i === first ? 'var(--paper)' : 'var(--ink)'; });
  };
  const count = () => new Set(to.map((_, i) => find(i))).size, groups = () => (count() === 1 ? 'There is one group.' : `There are ${count()} groups.`);
  const tap = i => {
    if (first === null) { first = i; draw(); return f.note(`${names[i]} holds out a hand. Tap on another guest.`); }
    const j = first; first = null; if (i === j) { draw(); return f.note(groups()); }
    const a = find(j), b = find(i);
    if (a === b) { draw(); return f.note(`${names[j]} and ${names[i]} both arrive at ${names[a]}, so they are in the same group already. ${groups()}`); }
    to[a] = b; draw(); f.note(`${a === j && b === i ? '' : `The leaders of the two groups are ${names[a]} and ${names[b]}. `}Now ${names[a]} follows ${names[b]}, and the two groups are one. ${groups()}`);
  };
  const reset = () => { to = names.map((_, i) => i); first = null; draw(); f.note('Eight guests, and everybody is a group of one.'); };
  f.button('Start again', reset); reset();
});
fig('times', f => {
  const A = [[13, 15], [9, 11], [16, 18], [10, 12], [14.5, 15.5]], B = [...A].sort((a, b) => a[0] - b[0]), s = f.svg(250), X = t => 20 + (t - 8) * 32;
  for (let t = 8; t <= 18; t++) { s.line(X(t), 14, X(t), 212, { stroke: 'square', w: 1.4 }); s.text(X(t), 232, t, { a: 'm', size: 12, fill: 'pencil' }); }
  const bars = A.map(([a, b]) => s.rect(X(a), 0, X(b) - X(a), 18, { fill: 'blue-w', stroke: 'blue', w: 1.6, r: 3 })), out = s.g(), clock = t => (t % 1 ? `half past ${Math.floor(t)}` : t);
  s.line(14, 164, 346, 164, { stroke: 'pencil', w: 1.4 }); s.text(16, 208, 'joined', { size: 12, fill: 'pencil' });
  const F = [{ y: A.map((_, i) => i), J: [], say: 'Five bookings of a room, in the order in which they were made.' }, { y: A.map(a => B.indexOf(a)), J: [], say: 'We sort them by their beginning.' }];
  { const J = []; B.forEach(([a, b], i) => { let say; if (J.length && a <= J.at(-1)[1]) { const e = J.at(-1); say = `This one begins at ${clock(a)}, before the last one is over at ${clock(e[1])}. So the two are joined.`; e[1] = Math.max(e[1], b); } else { say = J.length ? `This one begins at ${clock(a)}, when the last one is over. So something new starts.` : 'The first one is copied down.'; J.push([a, b]); } F.push({ y: F[1].y, J: J.map(j => [...j]), now: i, say }); }); }
  f.steps(F.length, k => {
    const { y, J, now, say } = F[k];
    bars.forEach((b, i) => { b.set({ y: 18 + y[i] * 28, fill: y[i] === now ? 'amber-w' : now !== undefined && y[i] < now ? 'paper' : 'blue-w', stroke: y[i] === now ? 'amber' : 'blue' }); });
    out.clear(); J.forEach(([a, b]) => out.rect(X(a), 174, X(b) - X(a), 18, { fill: 'green-w', stroke: 'green', w: 1.8, r: 3 })); f.note(say);
  });
});
fig('needle', f => {
  const W = [['the', .5], ['a', .25], ['my', .15], ['this', .1]], pen = ['blue', 'amber', 'green', 'violet'], s = f.svg(236), L = 20, wide = 320, n = [0, 0, 0, 0]; let from = 0;
  const edge = W.map(([w, p], i) => { const x = L + from * wide; s.rect(x, 40, p * wide, 30, { fill: pen[i] + '-w', stroke: pen[i], w: 1.8 }); s.text(x + p * wide / 2, 60, w, { a: 'm', size: 14, bold: 1 }); from += p; return from; });
  const pin = s.g(); pin.line(0, 10, 0, 36, { stroke: 'red', w: 2.4 }); pin.poly([[-5, 32], [5, 32], [0, 42]], { fill: 'red' }); pin.show(false);
  const bars = W.map(([w, p], i) => { const y = 96 + i * 33; s.text(L + 34, y + 15, w, { a: 'e', size: 13 }); const b = s.rect(L + 44, y, 0, 20, { fill: pen[i] + '-w', stroke: pen[i], w: 1.6 }); s.line(L + 44 + p * 400, y - 4, L + 44 + p * 400, y + 24, { stroke: 'ink', w: 2 }); return [b, s.text(0, y + 15, '', { size: 13 })]; });
  const draw = () => { const all = n.reduce((a, b) => a + b) || 1; bars.forEach(([b, t], i) => { const w = n[i] / all * 400; b.set({ width: Math.min(276, w) }); t.set({ x: L + 52 + Math.max(Math.min(276, w), W[i][1] * 400) > 300 ? 306 : L + 52 + Math.max(Math.min(276, w), W[i][1] * 400) }).write(n[i] || w ? Math.round(n[i] / all * 100) + '%' : ''); }); };
  const drop = k => { let r; for (let j = 0; j < k; j++) { r = Math.random(); n[edge.findIndex(e => r < e) < 0 ? 3 : edge.findIndex(e => r < e)]++; } pin.show().move(L + r * wide, 0); draw(); const all = n.reduce((a, b) => a + b); f.note(k === 1 ? `The needle has hit "${W[edge.findIndex(e => r < e)][0]}". ${all === 1 ? 'This was the first one.' : `${commas(all)} needles so far.`}` : `${commas(all)} needles so far. The black lines show the real chances.`); };
  f.button('Drop a needle', () => drop(1)); f.button('Drop 1,000', () => drop(1000)); draw(); f.note('The black lines show the chances of the four words.');
});
