fig('grades', f => {
  const s = f.svg(270), qs = [['marks >= 80 ?', 'A', 80], ['marks >= 60 ?', 'B', 60], ['marks >= 40 ?', 'C', 40]];
  const rows = qs.map(([q, g], i) => {
    const y = 24 + i * 60, down = s.arrow(100, y + 32, 100, y + 58), right = s.arrow(170, y + 16, 236, y + 16);
    s.text(108, y + 49, 'no', { size: 12, fill: 'pencil' }); s.text(196, y + 10, 'yes', { size: 12, fill: 'pencil' });
    return { down, right, q: s.box(30, y, 140, 32, q, { mono: 1 }), a: s.box(240, y, 60, 32, g, { bold: 1, size: 16 }) };
  });
  const last = s.box(70, 204, 60, 32, 'F', { bold: 1, size: 16 });
  const paint = (arrow, on) => { for (const c of arrow.el.children) { c.style.stroke = on ? 'var(--blue)' : 'var(--pencil)'; if (c.tagName === 'polygon') c.style.fill = c.style.stroke; } arrow.set({ o: on ? 1 : .35 }); };
  const m = f.slider('marks', { min: 0, max: 100, step: 1, value: 72 }, v => {
    let open = true;
    rows.forEach((r, i) => {
      const yes = open && v >= qs[i][2];
      r.q.set({ o: open ? 1 : .35 }); r.q.shape.set({ fill: open ? 'blue-w' : 'paper', stroke: open ? 'blue' : 'ink' });
      paint(r.right, yes); r.a.shape.set({ fill: yes ? 'green-w' : 'paper', stroke: yes ? 'green' : 'pencil' }); r.a.set({ o: yes ? 1 : .35 });
      if (yes) open = false; paint(r.down, open);
    });
    last.shape.set({ fill: open ? 'green-w' : 'paper', stroke: open ? 'green' : 'pencil' }); last.set({ o: open ? 1 : .35 });
    const g = qs.findIndex(q => v >= q[2]), asked = g < 0 ? 3 : g + 1;
    f.note(`With ${v} marks Python asks ${['', 'one question', 'two questions', 'three questions'][asked]} and the grade is <strong>${g < 0 ? 'F' : qs[g][1]}</strong>.`);
  });
  m.input.dispatchEvent(new Event('input'));
});
