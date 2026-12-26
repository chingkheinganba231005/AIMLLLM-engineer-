fig('areas', f => {
  const s = f.svg(200), cols = [['Your folder', 'blue'], ['Staging area', 'amber'], ['History', 'green']];
  cols.forEach(([t, c], i) => { s.rect(10 + i * 117, 36, 106, 120, { fill: c + '-w', stroke: c, w: 1.5, r: 4 }); s.text(63 + i * 117, 26, t, { a: 'm', bold: 1 }); });
  const g = s.g(), file = (x, y, t, c) => g.box(x, y, 82, 28, t, { size: 12, stroke: c || 'ink' });
  const say = ['You have edited train.py. Git sees that it is different, but nothing has been saved.', '<code>git add train.py</code> puts the changed file into the staging area.',
    '<code>git commit -m "Train for ten epochs"</code> takes the snapshot, and it joins the history.', 'You edit the file again. The snapshot in the history stays as it was.'];
  f.steps(4, i => {
    g.clear(); file(22, 50, i === 3 ? 'train.py *' : i === 0 ? 'train.py *' : 'train.py', i === 0 || i === 3 ? 'red' : 'ink');
    if (i === 1) { file(139, 50, 'train.py', 'amber'); g.arrow(108, 64, 135, 64, { stroke: 'amber', w: 2 }); }
    file(256, 116, 'commit 1', 'green'); if (i > 1) { file(256, 60, 'commit 2', 'green'); g.arrow(297, 90, 297, 113, { stroke: 'green' }); }
    if (i === 2) g.arrow(226, 74, 252, 74, { stroke: 'amber', w: 2 });
    f.note(say[i]);
  });
});
fig('graph', f => {
  const s = f.svg(210), g = s.g(), P = { A: [36, 70], B: [96, 70], C: [166, 140], E: [226, 140], D: [226, 70], M: [306, 70] };
  const par = { B: ['A'], C: ['B'], E: ['C'], D: ['B'], M: ['D', 'E'] };
  const show = [['AB', 'B'], ['AB', 'B', 'B'], ['ABC', 'B', 'C'], ['ABCE', 'B', 'E'], ['ABCED', 'D', 'E'], ['ABCEDM', 'M', 'E']];
  const say = ['There are two commits on <code>main</code>.', '<code>git switch -c idea</code> puts a second label on the same commit.', 'A commit on the branch. Only the label <code>idea</code> moves.', 'One more commit on the branch.',
    'In the meantime somebody made a commit on <code>main</code>. The two lines have grown apart.', '<code>git merge idea</code> makes a commit with two parents, and it contains the work of both lines.'];
  f.steps(6, i => {
    const [on, m, d] = show[i]; g.clear();
    for (const k of on) for (const p of par[k] || []) g.line(...P[p], ...P[k], { stroke: 'pencil', w: 2 });
    for (const k of on) g.circle(...P[k], 11, { fill: 'CE'.includes(k) ? 'amber' : k === 'M' ? 'green' : 'blue' });
    const tag = (k, t, c, dy) => g.box(P[k][0] - 24, P[k][1] + dy, 48, 22, t, { size: 12, fill: c + '-w', stroke: c });
    tag(m, 'main', 'blue', -42); if (d) tag(d, 'idea', 'amber', 20);
    f.note(say[i]);
  });
});
