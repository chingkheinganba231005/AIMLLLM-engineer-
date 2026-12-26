fig('kitchen', f => {
  const s = f.svg(200);
  const item = (x, w, name, sub, c) => {
    s.box(x, 50, w, 80, '', { stroke: c, fill: c + '-w' });
    s.text(x + w / 2, 86, name, { a: 'm', bold: 1, size: 14 });
    s.text(x + w / 2, 106, sub, { a: 'm', size: 12 });
  };
  item(12, 92, 'Processor', 'the cook', 'amber'); item(134, 92, 'Memory', 'the worktop', 'blue'); item(256, 92, 'Storage', 'the store room', 'green');
  s.arrow(107, 80, 131, 80); s.arrow(131, 100, 107, 100); s.arrow(229, 80, 253, 80); s.arrow(253, 100, 229, 100);
  s.text(119, 40, 'quick', { a: 'm', size: 12, fill: 'pencil' }); s.text(241, 40, 'slow', { a: 'm', size: 12, fill: 'pencil' });
  s.text(180, 156, 'empty when the power is off', { a: 'm', size: 12, fill: 'pencil' });
  s.text(340, 176, 'keeps everything', { a: 'e', size: 12, fill: 'pencil' });
});

fig('switches', f => {
  const s = f.svg(160), on = [0, 1, 0, 0, 0, 0, 0, 1];
  const parts = on.map((_, i) => {
    const x = 12 + i * 42.5, v = 128 >> i, g = s.g(x, 40);
    s.text(x + 19, 28, v, { a: 'm', fill: 'pencil' });
    const back = g.rect(0, 0, 38, 60, { r: 6, w: 1.5, stroke: 'ink' }), knob = g.rect(5, 5, 28, 24, { r: 4 }), t = g.text(19, 80, '', { a: 'm', size: 15, bold: 1, mono: 1 });
    g.tap(() => { on[i] ^= 1; draw(); }, `Switch worth ${v}`);
    return { back, knob, t };
  });
  const draw = () => {
    parts.forEach((p, i) => { p.back.set({ fill: on[i] ? 'blue-w' : 'paper' }); p.knob.set({ y: on[i] ? 5 : 31, fill: on[i] ? 'blue' : 'pencil' }); p.t.write(on[i]); });
    const v = on.map((b, i) => b * (128 >> i)).filter(Boolean), sum = v.reduce((a, b) => a + b, 0);
    f.note(v.length > 1 ? `${v.join(' + ')} = <strong>${sum}</strong>${sum === 100 ? '. You made 100.' : ''}` : `The number is <strong>${sum}</strong>`);
  };
  draw();
});

fig('letters', f => {
  const s = f.svg(170), g = s.g();
  f.field('Cab', v => {
    g.clear(); const ch = [...v].slice(0, 6), W = 56, x0 = 180 - ch.length * W / 2;
    ch.forEach((c, i) => {
      const n = c.codePointAt(0), x = x0 + i * W;
      g.box(x + 4, 20, 48, 40, c, { size: 22, bold: 1 }); g.text(x + 28, 86, n, { a: 'm', size: 16, fill: 'blue', bold: 1 });
      if (n < 256) for (let b = 0; b < 8; b++) g.rect(x + 9 + (b % 4) * 10, 100 + (b >> 2) * 14, 7, 10, { fill: n >> (7 - b) & 1 ? 'blue' : 'paper', stroke: 'blue', w: 1, r: 1.5 });
      else g.text(x + 28, 112, 'needs more\nthan one box', { a: 'm', size: 9, fill: 'pencil' });
    });
    if (!ch.length) g.text(180, 80, 'Type something below', { a: 'm', fill: 'pencil' });
  }, 'A short word');
});

fig('toycpu', f => {
  const s = f.svg(280), prog = ['pick up box 0', 'add box 1', 'put it in box 2', 'stop'];
  s.text(20, 28, 'Program', { bold: 1 }); s.text(220, 28, 'Processor', { bold: 1 }); s.text(20, 196, 'Memory', { bold: 1 });
  const rows = prog.map((p, i) => { const g = s.g(20, 40 + i * 30), r = g.rect(0, 0, 160, 26, { r: 3 }); g.text(10, 18, p, { size: 14 }); return r; });
  s.box(220, 40, 120, 100, '', { fill: 'amber-w', stroke: 'amber' }); s.text(280, 62, 'holding', { a: 'm', size: 12, fill: 'pencil' });
  const reg = s.text(280, 106, '', { a: 'm', size: 34, bold: 1 });
  const mem = [15, 12, '', '', '', ''].map((v, i) => {
    const x = 20 + i * 54, b = s.box(x, 206, 50, 40, v, { size: 18, stroke: 'blue', fill: 'paper' });
    s.text(x + 25, 262, i, { a: 'm', size: 12, fill: 'pencil' }); return b;
  });
  const path = s.g(), say = ['Nothing has happened yet. The processor will start at the top.', 'It copied 15 out of box 0. Box 0 still holds 15, because reading does not empty a box.',
    'It read 12 from box 1 and added it to the number it was holding.', 'It copied the total into box 2, where the rest of the program could use it.', 'The program has finished.'];
  f.steps(5, i => {
    rows.forEach((r, j) => r.set({ fill: j === i - 1 ? 'amber-w' : 'none', stroke: j === i - 1 ? 'amber' : 'none' }));
    reg.write(['', 15, 27, 27, 27][i]); mem[2].label.write(i > 2 ? 27 : '');
    mem.forEach((m, j) => m.shape.set({ fill: j === i - 1 && i < 4 ? 'blue-w' : 'paper' }));
    path.clear(); if (i && i < 4) { const x = 45 + (i - 1) * 54; i < 3 ? path.curve(x, 202, 246, 144, -24, { stroke: 'blue' }) : path.curve(240, 144, x, 202, 24, { stroke: 'blue' }); }
    f.note(say[i]);
  });
});
