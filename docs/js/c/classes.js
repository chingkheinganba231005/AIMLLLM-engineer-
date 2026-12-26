fig('objects', f => {
  const s = f.svg(230), names = ['Leima', 'Sana', 'Tomba', 'Chaoba'], bal = [], g = s.g();
  s.box(120, 14, 120, 66, '', { dash: '5 4', fill: 'none', stroke: 'pencil' }); s.text(180, 34, 'class Account', { a: 'm', bold: 1 });
  s.text(132, 54, 'owner', { size: 12, fill: 'pencil' }); s.line(176, 56, 228, 56, { stroke: 'pencil', w: 1 }); s.text(132, 72, 'balance', { size: 12, fill: 'pencil' }); s.line(180, 74, 228, 74, { stroke: 'pencil', w: 1 });
  const draw = () => {
    g.clear();
    bal.forEach((b, i) => {
      const x = 10 + i * 87; g.arrow(180, 84, x + 40, 124, { stroke: 'pencil', w: 1.2, head: 6 });
      const c = g.g(x, 128); c.rect(0, 0, 80, 74, { fill: 'blue-w', stroke: 'blue', w: 1.5, r: 3 });
      c.text(8, 20, 'owner', { size: 11, fill: 'pencil' }); c.text(8, 35, names[i], { bold: 1 }); c.text(8, 52, 'balance', { size: 11, fill: 'pencil' }); c.text(8, 67, b, { bold: 1 });
      c.tap(() => { bal[i] += 10; draw(); f.note(`<code>${names[i].toLowerCase()}.deposit(10)</code> changed only that one object.`); }, `Put 10 into the account of ${names[i]}`);
    });
    btn.disabled = bal.length === 4;
  };
  const btn = f.button('Make another account', () => { bal.push(0); draw(); f.note(`<code>${names[bal.length - 1].toLowerCase()} = Account("${names[bal.length - 1]}")</code> filled in a new copy of the form.`); });
  bal.push(0, 0); draw(); f.note('Two accounts have been made so far.');
});
