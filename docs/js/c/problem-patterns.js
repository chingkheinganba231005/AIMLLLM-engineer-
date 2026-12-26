fig('window', f => {
  const T = 'abcabdeb', s = f.svg(150), W = 40, x0 = 20, frames = [[0, -1, 0, 'The window is empty.']];
  { let l = 0, best = 0; const ins = new Set(); for (let r = 0; r < T.length; r++) { const c = T[r]; while (ins.has(c)) { ins.delete(T[l]); l++; frames.push([l, r - 1, best, `The next letter is ${c}, and it is already in the window. So the left edge moves on and lets ${T[l - 1]} go.`, r]); } ins.add(c); best = Math.max(best, r - l + 1); frames.push([l, r, best, `The letter ${c} is new, so the right edge moves forward.`]); } frames.push([l, T.length - 1, best, 'The end of the text has been reached.']); }
  const win = s.rect(0, 34, 0, 56, { fill: 'amber-w', stroke: 'amber', w: 2, r: 4 });
  const L = [...T].map((c, i) => s.box(x0 + i * W + 4, 42, W - 8, 40, c, { size: 18, bold: 1, stroke: 'blue' })), t = s.text(20, 124, '', { bold: 1 });
  f.steps(frames.length, k => { const [l, r, b, say, nx] = frames[k]; win.set({ x: x0 + l * W, width: Math.max(0, (r - l + 1) * W) }).show(r >= l); L.forEach((q, i) => q.shape.set({ fill: i === nx ? 'red-w' : i >= l && i <= r ? 'blue-w' : 'paper', stroke: i === nx ? 'red' : 'blue' })); t.write(`longest so far: ${b}`); f.note(say); });
});
