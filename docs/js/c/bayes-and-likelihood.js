fig('crowd', f => {
  const s = f.svg(270), C = 40, R = 25, D = Array.from({ length: 1000 }, (_, i) => s.circle(14 + (i % C) * 8.5, 14 + (i / C | 0) * 10, 3, { fill: 'square' }));
  const order = Array.from({ length: 1000 }, (_, i) => (i % R) * C + (i / R | 0));
  const draw = () => { const ill = Math.round(a.value * 10), hit = Math.round(ill * b.value / 100), fa = Math.round((1000 - ill) * c.value / 100); order.forEach((q, i) => { const sick = i < ill, pos = sick ? i < hit : i - ill < fa; D[q].set({ fill: sick ? 'red' : pos ? 'paper' : 'square', stroke: pos ? 'ink' : 'none', w: 1.6, r: pos ? 3.2 : 3 }); });
    f.note(hit + fa ? `${hit + fa} people have a positive test, and ${hit} of them are ill. That is <strong>${(100 * hit / (hit + fa)).toFixed(0)} percent</strong>.` : 'Nobody has a positive test.'); };
  const a = f.slider('how many people are ill', { min: .5, max: 50, step: .5, value: 1, show: v => v + '%' }, draw), b = f.slider('ill people with a positive test', { min: 50, max: 100, step: 1, value: 90, show: v => v + '%' }, draw), c = f.slider('healthy people with a false alarm', { min: 0, max: 30, step: 1, value: 9, show: v => v + '%' }, draw); draw();
});
fig('likelihood', f => {
  const s = f.svg(230), p = f.plot(s, { x: [0, 1], y: [0, 1.12], box: [24, 18, 312, 170], xt: [0, .2, .4, .6, .8, 1], yt: 0, xl: 'probability of heads', yl: 'how well it fits' }), c = p.fn(x => x, { stroke: 'amber', w: 2.8 }), l = p.seg(0, 0, 0, 0, { stroke: 'green', w: 1.5, dash: '4 3' }), d = p.dot(0, 1, { fill: 'green', r: 5 });
  const N = [10, 20, 50, 200, 1000]; const draw = () => { const n = N[a.value], h = Math.round(n * b.value), q = h / n, g = x => (x <= 0 ? (h ? -1e9 : 0) : h * Math.log(x)) + (x >= 1 ? (n - h ? -1e9 : 0) : (n - h) * Math.log(1 - x)), m = g(q); c.to(x => Math.exp(g(x) - m)); d.to(q, 1); l.to(q, 0, q, 1); f.note(`${h} heads in ${commas(n)} tosses. The best explanation is a coin with p = <strong>${+q.toFixed(3)}</strong>.`); };
  const a = f.slider('number of tosses', { min: 0, max: 4, step: 1, value: 0, show: i => commas(N[i]) }, draw), b = f.slider('share of heads that we saw', { min: 0, max: 1, step: .1, value: .7, show: v => fmt(v, 1) }, draw); draw();
});
