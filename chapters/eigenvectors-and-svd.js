fig('eigen', f => {
  const s = f.svg(300), O = [180, 150], U = 42, g = s.g(); let v = [1, .1]; const pt = p => [O[0] + p[0] * U, O[1] - p[1] * U];
  s.line(0, O[1], 360, O[1], { stroke: 'pencil', w: 1 }); s.line(O[0], 0, O[0], 300, { stroke: 'pencil', w: 1 }); s.circle(...O, U, { fill: 'none', stroke: 'square', w: 1.5 });
  const h = f.drag(s.circle(0, 0, 15, { fill: 'blue', o: .22 }), (x, y) => { const a = Math.atan2(O[1] - y, x - O[0]), n = Math.PI / 4 * Math.round(a / (Math.PI / 4)), q = Math.abs(a - n) < .05 ? n : a; v = [Math.cos(q), Math.sin(q)]; draw(); }, { where: () => pt(v), step: 6 });
  const draw = () => { const w = [2 * v[0] + v[1], v[0] + 2 * v[1]], L = Math.hypot(...w), c = (v[0] * w[0] + v[1] * w[1]) / L, on = c > .9995; g.clear();
    if (on) g.line(...pt([-4 * v[0], -4 * v[1]]), ...pt([4 * v[0], 4 * v[1]]), { stroke: 'amber', w: 9, o: .35 }); g.arrow(...O, ...pt(w), { stroke: 'green', w: 3 }); g.arrow(...O, ...pt(v), { stroke: 'blue', w: 3 }); h.set({ cx: pt(v)[0], cy: pt(v)[1] });
    f.note(on ? `Found one. The arrow is ${fmt(L, 1) === '1.0' ? 'left as it is, so its eigenvalue is <strong>1</strong>' : `made ${fmt(L, 0)} times longer, so its eigenvalue is <strong>${fmt(L, 0)}</strong>`}.` : `The arrow was turned by ${Math.round(Math.acos(Math.min(1, c)) * 180 / Math.PI)} degrees.`); }; draw();
});
fig('threesteps', f => {
  const s = f.svg(270), O = [180, 135], U = 44, g = s.g(), a = -.6, b = .5, R = (t, [x, y]) => [Math.cos(t) * x - Math.sin(t) * y, Math.sin(t) * x + Math.cos(t) * y];
  s.line(0, O[1], 360, O[1], { stroke: 'pencil', w: 1 }); s.line(O[0], 0, O[0], 270, { stroke: 'pencil', w: 1 });
  let st = [0, 0, 0]; const map = p => { let q = R(a * st[0], p); q = [q[0] * (1 + 1.6 * st[1]), q[1] * (1 - .45 * st[1])]; return R(b * st[2], q); }, pt = p => { const [x, y] = map(p); return [O[0] + x * U, O[1] - y * U]; };
  const draw = () => { g.clear(); g.poly(Array.from({ length: 72 }, (_, i) => pt([Math.cos(i * Math.PI / 36), Math.sin(i * Math.PI / 36)])), { fill: 'blue-w', stroke: 'blue', w: 2 }); g.arrow(...O, ...pt(R(-a, [1, 0])), { stroke: 'red', w: 2.5 }); g.arrow(...O, ...pt(R(-a, [0, 1])), { stroke: 'violet', w: 2.5 }); };
  const say = ['A circle, and two arrows at a right angle.', 'First V\u1d40 turns everything, so that the two arrows lie on the axes.', 'Then \u03a3 stretches along the axes. The singular values here are 2.6 and 0.55.', 'Finally U turns the ellipse into its place.'];
  f.steps(4, i => { const from = [...st], to = [i > 0, i > 1, i > 2].map(Number); f.tween(600, k => { st = from.map((v, j) => v + (to[j] - v) * k); draw(); }); f.note(say[i]); });
});
fig('image', f => {
  const N = 96, src = document.createElement('canvas'); src.width = src.height = N; const c = src.getContext('2d'), grey = v => `rgb(${v},${v},${v})`;
  const sky = c.createLinearGradient(0, 0, 0, 60); sky.addColorStop(0, grey(120)); sky.addColorStop(1, grey(225)); c.fillStyle = sky; c.fillRect(0, 0, N, 62);
  c.fillStyle = grey(252); c.beginPath(); c.arc(70, 20, 9, 0, 7); c.fill(); c.fillStyle = grey(120); c.beginPath(); c.moveTo(0, 62); c.lineTo(0, 46); c.lineTo(18, 28); c.lineTo(34, 44); c.lineTo(52, 32); c.lineTo(76, 50); c.lineTo(96, 40); c.lineTo(96, 62); c.fill();
  const lake = c.createLinearGradient(0, 62, 0, 96); lake.addColorStop(0, grey(190)); lake.addColorStop(1, grey(90)); c.fillStyle = lake; c.fillRect(0, 62, N, 34); c.fillStyle = grey(235); for (let i = 0; i < 9; i++) c.fillRect(58 + (i * 7) % 11, 65 + i * 3.2, 14 - i, 1);
  c.fillStyle = grey(45); c.fillRect(14, 56, 26, 14); c.beginPath(); c.moveTo(9, 57); c.lineTo(27, 43); c.lineTo(45, 57); c.fill(); [16, 27, 37].forEach(x => c.fillRect(x, 70, 2, 10)); c.fillStyle = grey(240); c.fillRect(19, 60, 5, 6); c.fillRect(30, 60, 5, 10);
  c.fillStyle = grey(30); c.beginPath(); c.moveTo(58, 80); c.lineTo(88, 80); c.lineTo(82, 86); c.lineTo(63, 86); c.fill(); c.fillRect(71, 66, 2, 14); c.beginPath(); c.arc(72, 65, 2.6, 0, 7); c.fill();
  const px = c.getImageData(0, 0, N, N).data, A = Array.from({ length: N }, (_, j) => Float64Array.from({ length: N }, (_, i) => px[(i * N + j) * 4])), V = A.map((_, j) => Float64Array.from({ length: N }, (_, i) => +(i === j)));
  for (let sweep = 0; sweep < 12; sweep++) { let off = 0; for (let p = 0; p < N; p++) for (let q = p + 1; q < N; q++) { const x = A[p], y = A[q]; let a = 0, b = 0, d = 0; for (let i = 0; i < N; i++) { a += x[i] * x[i]; b += y[i] * y[i]; d += x[i] * y[i]; } if (Math.abs(d) < 1e-9 * Math.sqrt(a * b) + 1e-12) continue; off++; const z = (b - a) / (2 * d), t = Math.sign(z || 1) / (Math.abs(z) + Math.sqrt(1 + z * z)), co = 1 / Math.sqrt(1 + t * t), si = co * t; for (const M of [A, V]) { const u = M[p], w = M[q]; for (let i = 0; i < N; i++) { const g = u[i]; u[i] = co * g - si * w[i]; w[i] = si * g + co * w[i]; } } } if (!off) break; }
  const S = A.map(v => Math.hypot(...v)), order = S.map((_, i) => i).sort((a, b) => S[b] - S[a]), all = S.reduce((a, v) => a + v * v, 0);
  const out = f.canvas(N, N, { pixel: true }); out.el.style.cssText += 'width:min(20rem,86%);margin-inline:auto;border-radius:3px'; out.el.setAttribute('role', 'img'); out.el.setAttribute('aria-label', 'A hut and a boat on a lake in front of hills, shown with the chosen number of pieces');
  const draw = k => { const im = out.createImageData(N, N), B = new Float64Array(N * N); let kept = 0; for (const r of order.slice(0, k)) { kept += S[r] ** 2; const u = A[r], v = V[r]; for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) B[i * N + j] += u[i] * v[j]; } for (let i = 0; i < N * N; i++) { im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = B[i]; im.data[i * 4 + 3] = 255; } out.putImageData(im, 0, 0);
    const n = k * (2 * N + 1); f.note(`${k} piece${k > 1 ? 's' : ''}: ${commas(n)} numbers, where the full picture has ${commas(N * N)}.`); };
  f.slider('number of pieces', { min: 1, max: 47, step: 1, value: 4 }, draw); draw(4);
});
