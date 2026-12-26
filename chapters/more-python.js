fig('lazy', f => {
  const s = f.svg(210), N = 6, g = s.g();
  s.text(20, 28, 'A list', { bold: 1 }); s.text(20, 128, 'A generator', { bold: 1 });
  f.steps(N + 1, i => {
    g.clear();
    for (let k = 0; k < N; k++) {
      const x = 20 + k * 42;
      const c = k === i - 1 ? 'amber' : 'blue';
      g.box(x, 40, 38, 32, k * k, { stroke: c, fill: c + '-w', bold: k === i - 1 });
      const now = k === i - 1;
      g.box(x, 140, 38, 32, now ? k * k : '', { stroke: now ? 'amber' : 'pencil', fill: now ? 'amber-w' : 'paper', dash: now ? null : '3 4', bold: 1, o: now ? 1 : .55 });
    }
    g.text(345, 58, `${N} in\nmemory`, { a: 'e', size: 12, fill: 'pencil' }); g.text(345, 158, `${i ? 1 : 0} in\nmemory`, { a: 'e', size: 12, fill: 'pencil' });
    f.note(i ? `The loop is using the value ${(i - 1) ** 2}. ${i > 1 ? 'The generator has forgotten everything before it.' : 'The generator has just made it.'}` : 'Before the loop starts, the list is already full and the generator has done nothing.');
  });
});
