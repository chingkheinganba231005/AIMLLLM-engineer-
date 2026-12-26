fig('clean', f => {
  const s = f.svg(230), names = ['the text', 'strip', 'lower', 'no signs', 'split'];
  const rows = names.map((n, i) => {
    const y = 14 + i * 42; s.text(12, y + 21, n, { size: 12, fill: 'pencil' });
    return { y, g: s.g() };
  });
  f.field("   Hello, is THIS your Umbrella?  ", v => {
    const a = v, b = a.trim(), c = b.toLowerCase(), d = c.replace(/[^\p{L}\p{M}\p{N}\s]/gu, ''), e = d.split(/\s+/).filter(Boolean);
    [a, b, c, d].forEach((t, i) => {
      const g = rows[i].g.clear(); g.rect(76, rows[i].y, 272, 30, { fill: i ? 'paper' : 'blue-w', stroke: 'blue', w: 1.2, r: 3 });
      const shown = [...t].slice(0, 36).join('').replace(/ /g, '\u00b7'); g.text(84, rows[i].y + 20, shown + ([...t].length > 36 ? '...' : ''), { mono: 1, size: 11.5 });
    });
    const g = rows[4].g.clear(); let x = 76, left = 0;
    e.forEach(w => { const W = w.length * 7 + 12; if (x + W > 340) { left++; return; } g.box(x, rows[4].y, W, 30, w, { mono: 1, size: 11.5, fill: 'green-w', stroke: 'green', w: 1.2 }); x += W + 4; });
    f.note(`${e.length} word${e.length === 1 ? '' : 's'} at the end${left ? `, and ${left} of them did not fit in the picture` : ''}. The small dots show where the spaces are.`);
  }, 'An untidy sentence');
});
