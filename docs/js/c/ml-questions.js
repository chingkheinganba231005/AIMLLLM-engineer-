fig('pictures', f => {
  const e = (x, t) => Math.exp(-x / t), T = [['training', 'blue'], ['validation', 'amber']];
  const noisy = (g, a, b, m, r, n = 200) => Array.from({ length: n + 1 }, (_, i) => { const x = a + (b - a) * i / n; return [x, g(x) + gauss(r) * m]; });
  // the axes, the legend, how to draw it, the possible answers (the first one is right), and the reason
  const Q = [
    { x: [0, 10], y: [0, 2.5], xl: 'rounds through the data', yl: 'loss', key: T, draw(p) { p.fn(x => .55 + 1.8 * e(x, 2.2)); p.fn(x => .32 + 1.7 * e(x, 2), { stroke: 'amber', w: 2.4 }); },
      a: ['Dropout works only in the training', 'The model overfits', 'The learning rate is too high'], why: 'Dropout makes the work harder during the training and is switched off for the validation. The training loss is also an average over the whole round, and the validation comes at the end of it. If the distance is large, check whether the validation examples are simply easier.' },
    { x: [0, 4], y: [0, 3], xl: 'rounds through the data', yl: 'loss', key: T.slice(0, 1), draw(p, r) { p.curve(noisy(x => .55 + 1.9 * e(x, 1.1) + .24 * Math.sin(2 * Math.PI * x), 0, 4, .05, r), { w: 1.8 }); },
      a: ['The data is not shuffled', 'The batch is too large', 'The model is too small'], why: 'The same wave comes back in every round, so the easy and the difficult examples always appear in the same order. Shuffle them before each round.' },
    { x: [0, 4], y: [0, 3], xl: 'rounds through the data', yl: 'loss', key: T, low: 62, draw(p, r) { p.curve(noisy(x => [2 + .9 * e(x, .15), 1.45, .8, .35][Math.min(3, Math.floor(x))] - .12 * (x % 1), 0, 3.999, .05, r), { w: 1.8 }); p.fn(x => 2.05 + .85 * e(x, .3) + .075 * Math.max(0, x - 1) ** 1.8, { stroke: 'amber', w: 2.4 }); },
      a: ['The model learns the examples by heart', 'Everything is fine', 'The data is not shuffled'], why: 'At the start of each round the loss jumps down, because the model meets examples that it has seen before. The validation loss doesn\'t follow it. You often see this when a large language model is fine-tuned on little data.' },
    { x: [0, 100], y: [0, 40], xl: 'examples, in thousands', yl: 'error in percent', key: T, draw(p) { p.fn(x => 23 - 20 * e(x, 14)); p.fn(x => 25 + 26 * e(x + 6, 13), { stroke: 'amber', w: 2.4 }); },
      a: ['Try a more flexible model', 'Collect more data', 'Use a stronger penalty'], why: 'The two errors have met, and both are high. The model can\'t follow the pattern, so more rows won\'t change anything. Better features could help too.' },
    { x: [0, 100], y: [0, 40], xl: 'examples, in thousands', yl: 'error in percent', key: T, draw(p) { p.fn(x => 2 + 3 * (1 - e(x, 60))); p.fn(x => 11 + 30 * e(x + 4, 62), { stroke: 'amber', w: 2.4 }); },
      a: ['Collect more data', 'Try a more flexible model', 'Train for a longer time'], why: 'The error on new data is still falling, and there is a wide gap between the curves. With more examples it will become smaller.' },
    { x: [0, 1], y: [0, 1], xl: 'share of false alarms', yl: 'share of the cases that are found', draw(p) { p.seg(0, 0, 1, 1, { stroke: 'pencil', dash: '5 5' }); p.fn(x => x ** 2.8, { w: 2.4 }); },
      a: ['The two classes are swapped', 'The model only guesses', 'The limit is too high'], why: 'A model that guesses would lie on the dashed line. This one knows something, but it says the opposite. Look for a mistake in the labels or in a sign.' },
    { x: [0, 1], y: [0, 1], xl: 'what the model says', yl: 'how often it happens', draw(p) { p.seg(0, 0, 1, 1, { stroke: 'pencil', dash: '5 5' }); const q = [.05, .15, .25, .35, .45, .55, .65, .75, .85, .95].map(x => [x, .5 + (x - .5) * .55]); p.curve(q, { w: 1.5 }); q.forEach(v => p.dot(...v)); },
      a: ['The model is too sure of itself', 'The model is too careful', 'The order of the cases is wrong'], why: 'Where it says 95 percent, the thing happens in only about 75 percent of the cases. The order is right, because the points rise. You can correct the probabilities afterwards, for example with a temperature.' },
    { x: [0, 100], y: [-60, 60], xt: 0, yt: [-50, 50], xl: 'prediction', yl: 'error', draw(p, r) { for (let i = 0; i < 130; i++) { const x = 4 + 94 * r(); p.dot(x, Math.max(-58, Math.min(58, gauss(r) * x * .27)), { r: 2.6 }); } },
      a: ['Predict the logarithm', 'Collect more data', 'Remove the points on the right'], why: 'The errors grow with the value, as they do with prices and incomes. The logarithm turns "10 percent wrong" into the same distance everywhere.' },
    { x: [0, 100], y: [-60, 60], xt: 0, yt: [-50, 50], xl: 'prediction', yl: 'error', draw(p, r) { for (let i = 0; i < 130; i++) { const x = 2 + 96 * r(); p.dot(x, .026 * (x - 50) ** 2 - 22 + gauss(r) * 7, { r: 2.6 }); } },
      a: ['The model has missed a bend', 'The errors are only noise', 'The errors grow with the value'], why: 'The errors are positive at both ends and negative in the middle. Somebody has put a straight line through something that is curved. Add a square, or take a model that can bend.' },
    { x: [0, 60], y: [.7, 1], yt: [.7, .8, .9, 1], fy: v => Math.round(v * 100) + '%', xl: 'day', yl: 'share of right answers', draw(p, r) { p.curve(noisy(x => (x < 38 ? .93 : .8), 0, 60, .006, r, 60), { w: 2 }); },
      a: ['Something was changed on that day', 'The world is changing slowly', 'The model has overfitted'], why: 'A model doesn\'t get worse overnight by itself. Look for a new release, for a column that is suddenly empty, or for a value that now comes in a different unit.' },
    { x: [0, 400], y: [0, 60], yt: 0, xl: 'milliseconds for one answer', yl: 'number of requests', draw(p) { for (let i = 0; i < 20; i++) { const x = 10 + i * 20, h = 52 * e((x - 60) ** 2, 1100) + 34 * e((x - 290) ** 2, 2600); if (h > .6) p.bar(x, h, 13); } },
      a: ['There are two kinds of requests', 'The server is overloaded', 'Most answers take 150 milliseconds'], why: 'Perhaps some of the answers come out of a cache and the others have to be calculated. The average lies between the two hills, where there is hardly any request. So look at the two kinds separately.' },
    { x: [1, 9], y: [0, 100], xt: [1, 2, 3, 4, 5, 6, 7, 8, 9], yt: 0, xl: 'number of groups', yl: 'total distance to the centres', draw(p) { const q = [96, 62, 36, 13, 11, 9.5, 8.3, 7.3, 6.5].map((v, i) => [i + 1, v]); p.curve(q, { w: 2 }); q.forEach(v => p.dot(...v)); },
      a: ['Take 4 groups', 'Take 9 groups', 'Take 2 groups'], why: 'Up to four groups the total falls quickly, and after that it only creeps. The largest number of groups always has the smallest total, so the lowest point can\'t be the rule.' },
  ];
  const s = f.svg(232), row = document.createElement('div'); row.className = 'pick'; f.panel.append(row);
  let i = -1, good = 0, done = 0;
  const next = () => {
    i = (i + 1) % Q.length; const q = Q[i]; s.clear();
    const p = f.plot(s, { box: [44, 26, 298, 162], xt: 5, yt: 4, ...q }); q.draw(p, rand(i + 5));
    (q.key || []).forEach(([t, c], k) => { const x = 226, y = 40 + (q.low || 0) + k * 18; s.line(x, y - 4, x + 18, y - 4, { stroke: c, w: 2.5 }); s.text(x + 24, y, t, { size: 12 }); });
    const order = [0, 1, 2]; for (let k = 2; k > 0; k--) { const j = Math.floor(Math.random() * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; }
    row.replaceChildren(...order.map(k => Object.assign(document.createElement('button'), { type: 'button', textContent: q.a[k], onclick: ev => {
      if (row.dataset.over) return; row.dataset.over = 1; done++; if (!k) good++;
      [...row.children].forEach(b => { if (b.textContent === q.a[0]) { b.style.borderColor = 'var(--green)'; b.style.background = 'var(--green-w)'; } else if (b === ev.currentTarget) { b.style.borderColor = 'var(--red)'; b.style.background = 'var(--red-w)'; } });
      f.note(`${k ? 'Not quite.' : 'Yes.'} ${q.why} You have ${good} of ${done} right.`); go.disabled = false;
    } })));
    delete row.dataset.over; go.disabled = true; f.note(`Picture ${i + 1} of ${Q.length}.`);
  };
  const go = f.button('Next one', next); next();
});
