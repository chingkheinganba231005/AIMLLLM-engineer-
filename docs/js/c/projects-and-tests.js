fig('envs', f => {
  const s = f.svg(230), g = s.g();
  f.pick(['One shared place', 'One for each project'], i => {
    g.clear();
    g.box(20, 24, 140, 46, 'Old project\nneeds version 1', { stroke: 'blue', fill: 'blue-w' }); g.box(200, 24, 140, 46, 'New project\nneeds version 2', { stroke: 'blue', fill: 'blue-w' });
    if (!i) {
      g.box(100, 130, 160, 60, 'packages\nversion 2', { stroke: 'ink' });
      g.arrow(90, 72, 140, 126, { stroke: 'red', w: 2 }); g.arrow(270, 72, 220, 126, { stroke: 'green', w: 2 });
      g.text(62, 112, 'broken', { fill: 'red', bold: 1 }); g.text(256, 112, 'works', { fill: 'green', bold: 1 });
    } else {
      [['version 1', 20], ['version 2', 200]].forEach(([t, x]) => { g.box(x, 130, 140, 60, '.venv\n' + t, { stroke: 'ink' }); g.arrow(x + 70, 72, x + 70, 126, { stroke: 'green', w: 2 }); g.text(x + 78, 106, 'works', { fill: 'green', bold: 1 }); });
    }
  });
});
