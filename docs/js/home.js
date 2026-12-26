/* The figure on the contents page: a line that keeps moving to where its errors are smallest. */
fig('home', f => {
  const s = f.svg(240), pts = [[50, 176], [90, 150], [130, 158], [180, 108], [220, 118], [270, 74], [315, 62]];
  const gaps = pts.map(() => s.line(0, 0, 0, 0, { stroke: 'red', w: 2 }));
  const line = s.line(0, 0, 0, 0, { stroke: 'amber', w: 3.5 });
  let a = .5, b = 60;
  const dots = pts.map((p, i) => f.drag(s.circle(p[0], p[1], 9, { fill: 'blue', stroke: 'paper', w: 2 }), (x, y) => {
    pts[i] = [Math.max(12, Math.min(348, x)), Math.max(12, Math.min(228, y))]; run.start();
  }, { where: () => pts[i], step: 10, label: 'A data point. Move it with the arrow keys.' }));
  const run = f.loop(() => {
    let mx = 0, my = 0, xy = 0, xx = 0;
    for (const [x, y] of pts) { mx += x / pts.length; my += y / pts.length; }
    for (const [x, y] of pts) { xy += (x - mx) * (y - my); xx += (x - mx) ** 2; }
    const A = xy / (xx || 1), B = my - A * mx, d = Math.abs(A - a) * 180 + Math.abs(B - b);
    a += (A - a) * .07; b += (B - b) * .07; draw();
    return d > .05;
  });
  const draw = () => {
    line.set({ x1: 0, y1: b, x2: 360, y2: a * 360 + b });
    pts.forEach(([x, y], i) => { gaps[i].set({ x1: x, y1: y, x2: x, y2: a * x + b }); dots[i].set({ cx: x, cy: y }); });
  };
  if (!run.on) { a = -.45; b = 200; }
  draw();
});
