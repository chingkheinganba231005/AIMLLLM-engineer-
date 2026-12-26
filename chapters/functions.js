fig('machine', f => {
  const s = f.svg(160);
  const a = s.box(12, 54, 72, 52, '', { stroke: 'blue', fill: 'blue-w', size: 18, bold: 1 }), b = s.box(264, 54, 84, 52, '', { stroke: 'green', fill: 'green-w', size: 18, bold: 1 });
  s.box(116, 30, 116, 100, 'fare', { size: 22, bold: 1 });
  s.arrow(88, 80, 112, 80); s.arrow(236, 80, 260, 80);
  s.text(48, 44, 'km', { a: 'm', size: 12, fill: 'pencil' }); s.text(306, 44, 'dollars', { a: 'm', size: 12, fill: 'pencil' });
  const set = v => { a.label.write(v); b.label.write((29 + Math.max(0, v - 2) * 10.5).toFixed(2)); };
  const k = f.slider('length of the ride in kilometres', { min: 1, max: 30, step: 1, value: 6 }, set); set(k.value);
});
