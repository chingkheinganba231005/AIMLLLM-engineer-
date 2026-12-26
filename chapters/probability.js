fig('coin', f => {
  const s = f.svg(250), p = f.plot(s, { x: [1, 10000], y: [0, 1], log: 'x', box: [38, 18, 294, 190], yt: [0, .25, .5, .75, 1], fx: v => commas(v), xl: 'number of tosses', yl: 'share of heads' });
  p.seg(1, .5, 10000, .5, { stroke: 'pencil', dash: '4 4' }); const g = p.layer(), P = ['blue', 'amber', 'violet']; let seed = 1;
  const go = () => { const r = rand(seed++); g.clear(); const L = P.map(c => { let h = 0; const q = []; for (let n = 1; n <= 10000; n++) { h += r() < .5; if (n < 40 || n % Math.ceil(n / 40) === 0) q.push([n, h / n]); } return [p.curve([q[0]], { stroke: c, w: 2 }, g), q]; }); f.tween(1800, t => L.forEach(([l, q]) => l.to(q.slice(0, Math.max(2, Math.round(q.length * t)))))); f.note('Three people each toss a coin ten thousand times.'); };
  f.button('Toss again', go); go();
});
fig('given', f => {
  const s = f.svg(250), c = 23, x0 = 65, D = Array.from({ length: 100 }, (_, i) => ({ dark: i % 10 < 4 })); D.forEach((d, i) => { const r = i / 10 | 0, k = i % 10; d.rain = d.dark ? (r < 6 && k < 4) || (r === 6 && k < 0) : (k === 4 && r < 6); });
  const g = D.map((d, i) => { const x = x0 + (i % 10) * c, y = 10 + (i / 10 | 0) * c, q = s.g(x, y); q.rect(1, 1, c - 2, c - 2, { fill: d.dark ? 'pencil' : 'paper', stroke: 'pencil', w: 1, r: 3 }); if (d.rain) q.circle(c / 2, c / 2, 5, { fill: 'blue', stroke: 'paper', w: 1.5 }); return q; });
  f.pick(['All days', 'Given a dark sky', 'Given rain'], k => { const on = D.map(d => (k === 0 ? true : k === 1 ? d.dark : d.rain)), n = on.filter(Boolean).length, a = D.filter((d, i) => on[i] && (k === 2 ? d.dark : d.rain)).length; g.forEach((q, i) => q.set({ o: on[i] ? 1 : .13 }));
    f.note(k === 2 ? `It rained on ${n} days, and on ${a} of them the sky was dark. P(dark | rain) = <strong>${fmt(a / n)}</strong>` : k ? `The sky was dark on ${n} days, and it rained on ${a} of them. P(rain | dark) = <strong>${fmt(a / n)}</strong>` : `A filled square is a day with a dark sky, and a blue dot is rain. It rained on ${a} of ${n} days. P(rain) = <strong>${fmt(a / n)}</strong>`); });
});
