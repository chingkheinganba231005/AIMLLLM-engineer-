fig('clock', f => {
  // name, first and last minute, colour, and what belongs there
  const P = [
    ['Questions', 0, 7, 'blue', 'What is the goal, and which number will show that you have reached it? Who uses the system? What happens today without a model, and what does a mistake cost?'],
    ['Numbers', 7, 12, 'amber', 'How many requests arrive per second, how much data is there, and how long may an answer take? Round numbers are enough. They tell you whether you need one machine or a thousand.'],
    ['The simplest\nversion', 12, 17, 'green', 'Say what you would do without any machine learning, or with the simplest model. Draw the way from the data to the user with a few boxes.'],
    ['Data and\nmodel', 17, 27, 'violet', 'Where do the right answers come from? What is known at the moment of the prediction? Which model would you take, and why not another one?'],
    ['The part that\nthey choose', 27, 37, 'blue', 'Ask which box you should go into. Here they want to see how deep your knowledge goes. If you don\'t know something, say how you would find it out.'],
    ['Testing and\nrunning it', 37, 43, 'amber', 'How do you test it before the release, and how do you compare it with the old way? What do you watch, and what do the users see when it breaks?'],
    ['The end', 43, 45, 'green', 'Say in two sentences what you would build first and what you are the least sure about.'],
    ['The rest of\nthe hour', 45, 60, 'pencil', 'The greeting at the beginning and your own questions at the end also need their time. Often the whole round takes an hour.'],
  ];
  const s = f.svg(232), X = 116, Y = 116, R = 82, at = (m, r) => [X + r * Math.sin(m * Math.PI / 30), Y - r * Math.cos(m * Math.PI / 30)];
  const parts = P.map(([name, a, b, c], i) => { const [x1, y1] = at(a, R), [x2, y2] = at(b, R); return s.path(`M${X} ${Y}L${x1} ${y1}A${R} ${R} 0 0 1 ${x2} ${y2}Z`, { fill: mix(c, .14), stroke: 'ink', w: 1.4 }).tap(() => show(i), name.replace('\n', ' ')); });
  for (let m = 0; m < 60; m += 5) { const [x1, y1] = at(m, R + 3), [x2, y2] = at(m, R + (m % 15 ? 7 : 9)); s.line(x1, y1, x2, y2, { stroke: 'pencil', w: 1.4 }); }
  [[0, 0, 0], [15, 4, 4], [30, 0, 9], [45, -4, 4]].forEach(([m, dx, dy]) => { const [x, y] = at(m, R + 14); s.text(x + dx, y + dy, m, { a: 'm', size: 12, fill: 'pencil' }); });
  const hand = s.line(X, Y, X, Y - 62, { w: 4 }); s.circle(X, Y, 5, { fill: 'ink' }); [hand.el, s.el.lastChild].forEach(e => { e.style.pointerEvents = 'none'; });
  const title = s.text(240, 100, '', { size: 16, bold: 1 }), when = s.text(240, 150, '', { size: 13, fill: 'pencil' });
  let now = 0, run;
  const show = i => {
    const [name, a, b, c, t] = P[i], from = now, to = (a + b) / 2;
    parts.forEach((p, j) => p.set({ fill: mix(P[j][3], j === i ? .5 : .14) }));
    title.write(name); when.set({ y: name.includes('\n') ? 146 : 124 }); when.write(i === 7 ? '15 minutes' : `minutes ${a} to ${b}`);
    run && run.stop(); run = f.tween(350, k => { now = from + (to - from) * k; const [x, y] = at(now, 62); hand.set({ x2: x, y2: y }); }); f.note(t);
  };
  show(0);
});
