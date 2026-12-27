/* The drawing kit behind every figure in the book.
   A chapter calls fig('name', f => {...}) and draws on squared paper that is
   360 units wide, so that text keeps a readable size on a phone. */
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const pens = new Set(['ink', 'pencil', 'paper', 'square', 'wash', 'blue', 'red', 'green', 'amber', 'violet']);
  const pen = c => (typeof c === 'string' && pens.has(c.replace(/-w$/, '')) ? `var(--${c})` : c);
  const short = { w: 'stroke-width', r: 'rx', o: 'opacity', dash: 'stroke-dasharray', size: 'font-size' };
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // figures count things, and "1 steps" should read "1 step"
  const things = 'look|millisecond|second|comparison|place|number|trip|head|square|token|day|hour|step|request|job|conversation|dollar|piece|block|message';
  const one = t => String(t).replace(new RegExp(`(^|[^\\d.,$])1((?:</\\w+>)? )(${things})s\\b`, 'g'), (_, a, b, c) => `${a}1${b}${c}`);

  class Node {
    constructor(el) { this.el = el; }
    set(a = {}) {
      for (const k in a) {
        const v = a[k];
        if (v == null) continue;
        if (k === 'fill' || k === 'stroke') this.el.style[k] = pen(v);
        else if (k === 'a') this.el.setAttribute('text-anchor', { s: 'start', m: 'middle', e: 'end' }[v]);
        else if (k === 'bold') this.el.setAttribute('font-weight', v ? 680 : 400);
        else if (k === 'mono') this.el.classList.toggle('mono', !!v);
        else if (k === 'cls') this.el.classList.add(v);
        else if (k === 't') this.write(v);
        else this.el.setAttribute(k === 'r' && this.el.tagName === 'circle' ? 'r' : short[k] || k, v);
      }
      return this;
    }
    write(t) {
      const lines = one(t).split('\n');
      if (lines.length === 1) { this.el.textContent = lines[0]; return this; }
      this.el.textContent = '';
      lines.forEach((s, i) => {
        const span = document.createElementNS(NS, 'tspan');
        span.setAttribute('x', this.el.getAttribute('x'));
        if (i) span.setAttribute('dy', '1.25em');
        span.textContent = s;
        this.el.append(span);
      });
      return this;
    }
    move(x, y, extra = '') { this.el.setAttribute('transform', `translate(${x} ${y}) ${extra}`); return this; }
    on(ev, fn) { this.el.addEventListener(ev, fn); return this; }
    tap(fn, label) {
      this.el.classList.add('tap');
      this.el.setAttribute('tabindex', 0); this.el.setAttribute('role', 'button');
      if (label) this.el.setAttribute('aria-label', label);
      this.on('click', fn); this.on('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fn(e); } });
      return this;
    }
    show(yes = true) { this.el.style.display = yes ? '' : 'none'; return this; }
    remove() { this.el.remove(); }
  }

  const head = (x1, y1, x2, y2, s = 7) => {
    const t = Math.atan2(y2 - y1, x2 - x1);
    const p = d => `${x2 - s * Math.cos(t + d)},${y2 - s * Math.sin(t + d)}`;
    return `${x2},${y2} ${p(.45)} ${p(-.45)}`;
  };

  class Layer extends Node {
    add(tag, a) { const n = new Node(document.createElementNS(NS, tag)); this.el.append(n.el); return n.set(a); }
    g(x = 0, y = 0) { const l = new Layer(document.createElementNS(NS, 'g')); this.el.append(l.el); if (x || y) l.move(x, y); return l; }
    clear() { this.el.textContent = ''; return this; }
    rect(x, y, width, height, a) { return this.add('rect', { x, y, width, height, fill: 'none', ...a }); }
    circle(cx, cy, r, a) { return this.add('circle', { cx, cy, r, ...a }); }
    line(x1, y1, x2, y2, a) { return this.add('line', { x1, y1, x2, y2, stroke: 'ink', w: 1.5, 'stroke-linecap': 'round', ...a }); }
    path(d, a) { return this.add('path', { d, fill: 'none', stroke: 'ink', w: 1.8, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', ...a }); }
    poly(pts, a) { return this.add('polygon', { points: pts.map(p => p.join()).join(' '), ...a }); }
    text(x, y, t, a) { return this.add('text', { x, y, size: 13, t, ...a }); }
    arrow(x1, y1, x2, y2, a = {}) {
      const g = this.g(), c = a.stroke || 'ink';
      const l = g.line(x1, y1, x2, y2, { ...a, stroke: c }), h = g.add('polygon', { fill: c });
      g.at = (x1, y1, x2, y2) => {
        const s = a.head || 8, d = Math.hypot(x2 - x1, y2 - y1) || 1, k = Math.max(0, d - s * .8) / d;
        l.set({ x1, y1, x2: x1 + (x2 - x1) * k, y2: y1 + (y2 - y1) * k }); h.set({ points: d > 1 ? head(x1, y1, x2, y2, s) : '' });
        return g;
      };
      if (a.o) g.set({ o: a.o });
      return g.at(x1, y1, x2, y2);
    }
    curve(x1, y1, x2, y2, bend = 30, a = {}) {
      const dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1, c = a.stroke || 'ink';
      const cx = (x1 + x2) / 2 - dy / d * bend, cy = (y1 + y2) / 2 + dx / d * bend, g = this.g();
      g.path(`M${x1} ${y1}Q${cx} ${cy} ${x2} ${y2}`, { ...a, stroke: c });
      if (a.head !== false) g.add('polygon', { points: head(cx, cy, x2, y2, a.head || 7), fill: c });
      return g;
    }
    box(x, y, w, h, label = '', a = {}) {
      const g = this.g(), { size = 13, bold, mono, ink, ...rest } = a, lines = String(label).split('\n').length;
      g.shape = g.rect(x, y, w, h, { fill: 'paper', stroke: 'ink', w: 1.5, r: 3, ...rest });
      g.label = g.text(x + w / 2, y + h / 2 + size * .35 - (lines - 1) * size * .625, label, { a: 'm', size, bold, mono, fill: ink });
      return g;
    }
  }

  const nice = (a, b, n) => {
    const raw = (b - a) / n, m = 10 ** Math.floor(Math.log10(raw));
    const st = [1, 2, 2.5, 5, 10].map(k => k * m).find(k => k >= raw * .999), out = [];
    for (let v = Math.ceil(a / st - 1e-9) * st; v <= b + st * 1e-6; v += st) out.push(+v.toFixed(10));
    return out;
  };

  class Figure {
    constructor(el) {
      this.root = el; this.stage = el.querySelector('.stage'); this.seen = true;
      new IntersectionObserver(es => { this.seen = es.at(-1).isIntersecting; this.wake && this.wake(); }).observe(el);
    }
    svg(h, { w = 360, squares = true } = {}) {
      const el = document.createElementNS(NS, 'svg'), id = 'sq' + Math.random().toString(36).slice(2);
      el.setAttribute('viewBox', `0 0 ${w} ${h}`); el.setAttribute('role', 'img');
      const cap = this.root.querySelector('figcaption'); if (cap) el.setAttribute('aria-label', cap.textContent);
      this.stage.append(el); this.el = el;
      const top = new Layer(el);
      if (squares) {
        const p = new Layer(top.add('pattern', { id, width: 20, height: 20, patternUnits: 'userSpaceOnUse' }).el);
        p.path('M20 0H0V20', { stroke: 'square', w: 1 });
        top.rect(0, 0, w, h, { fill: `url(#${id})` }); top.rect(.5, .5, w - 1, h - 1, { stroke: 'square', w: 1 });
      }
      return top.g();
    }
    canvas(w, h, { pixel = false } = {}) {
      const el = document.createElement('canvas'), d = pixel ? 1 : 2;
      el.width = w * d; el.height = h * d; if (pixel) el.style.imageRendering = 'pixelated';
      this.stage.append(el); const c = el.getContext('2d'); c.scale(d, d); c.el = el;
      return c;
    }
    color(name) {
      const probe = document.createElement('i'); probe.style.color = `var(--${name})`; this.root.append(probe);
      const c = getComputedStyle(probe).color; probe.remove(); return c;
    }
    get panel() {
      if (!this._panel) { this._panel = document.createElement('div'); this._panel.className = 'controls'; this.stage.after(this._panel); }
      return this._panel;
    }
    slider(label, { min = 0, max = 1, step = .01, value = min, show = v => v } = {}, fn = () => {}) {
      const l = document.createElement('label'), o = document.createElement('output'), i = document.createElement('input');
      l.className = 'slider'; l.append(Object.assign(document.createElement('span'), { textContent: label }), o, i);
      Object.assign(i, { type: 'range', min, max, step, value });
      const api = { get value() { return +i.value; }, set value(v) { i.value = v; o.textContent = show(+i.value); }, el: l, input: i };
      const go = () => { o.textContent = show(+i.value); fn(+i.value); };
      i.addEventListener('input', go); o.textContent = show(+i.value); this.panel.append(l);
      return api;
    }
    button(label, fn) {
      const b = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: label });
      b.addEventListener('click', () => fn(b)); this.panel.append(b);
      return b;
    }
    pick(names, fn, start = 0) {
      const d = document.createElement('div'); d.className = 'pick'; d.setAttribute('role', 'group');
      const all = names.map((n, i) => {
        const b = Object.assign(document.createElement('button'), { type: 'button', textContent: n });
        b.addEventListener('click', () => go(i)); d.append(b); return b;
      });
      const go = i => { all.forEach((b, j) => b.setAttribute('aria-pressed', i === j)); fn(i); };
      this.panel.append(d); go(start);
      return go;
    }
    field(value, fn, label = 'Type here') {
      const i = Object.assign(document.createElement('input'), { type: 'text', value, spellcheck: false, autocomplete: 'off' });
      i.setAttribute('aria-label', label); i.setAttribute('autocapitalize', 'off'); i.addEventListener('input', () => fn(i.value)); this.panel.append(i); fn(value);
      return i;
    }
    steps(n, fn, { start = 0, loop = false } = {}) {
      let i = start;
      const back = this.button('Back', () => go(i - 1)), next = this.button('Next', () => go(loop && i === n - 1 ? 0 : i + 1));
      const count = Object.assign(document.createElement('span'), { className: 'count' }); this.panel.append(count);
      const go = k => {
        i = Math.max(0, Math.min(n - 1, k)); back.disabled = i === 0; next.disabled = !loop && i === n - 1;
        count.textContent = `${i + 1} of ${n}`; fn(i);
      };
      go(start);
      return go;
    }
    /* A row of questions with a few answers each, of which the first one is right. show(q, i) draws the question. */
    test(list, show, { word = 'Question', no = () => 'Not quite.' } = {}) {
      const row = document.createElement('div'); row.className = 'pick'; this.panel.append(row);
      let i = -1, good = 0, done = 0, open;
      const paint = (b, c) => { b.style.borderColor = `var(--${c})`; b.style.background = `var(--${c}-w)`; };
      const next = () => {
        const q = list[i = (i + 1) % list.length], order = q.a.map((_, k) => k);
        for (let k = order.length - 1; k > 0; k--) { const j = Math.floor(Math.random() * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; }
        const all = order.map(k => Object.assign(document.createElement('button'), { type: 'button', textContent: q.a[k], onclick: () => {
          if (!open) return; open = false; done++; good += !k;
          all.forEach((b, j) => { if (!order[j]) paint(b, 'green'); else if (order[j] === k) paint(b, 'red'); });
          this.note(`${k ? no(q) : 'Yes.'} ${q.why} You have ${good} of ${done} right.`); go.disabled = false;
        } }));
        open = true; row.replaceChildren(...all); go.disabled = true; this.note(`${word} ${i + 1} of ${list.length}.`); show(q, i);
      };
      const go = this.button('Next one', next); next();
    }
    note(t) {
      if (!this._note) {
        this._note = document.createElement('p'); this._note.className = 'note'; this._note.setAttribute('aria-live', 'polite');
        (this._panel || this.stage).after(this._note);
      }
      this._note.innerHTML = one(t);
    }
    loop(fn, on = true) {
      let last = 0, id = 0; const me = this;
      const tick = t => { id = 0; const dt = last ? Math.min(.05, (t - last) / 1000) : .016; last = t; if (api.on && me.seen) { if (fn(dt, t / 1000) === false) api.on = false; go(); } };
      const go = () => { if (!id && api.on && me.seen) id = requestAnimationFrame(tick); };
      const api = { on: on && !calm, start() { api.on = true; last = 0; go(); }, stop() { api.on = false; }, toggle() { api.on ? api.stop() : api.start(); return api.on; } };
      const old = me.wake; me.wake = () => { old && old(); last = 0; go(); };
      go();
      return api;
    }
    tween(ms, fn, done = () => {}) {
      if (calm || ms <= 0) { fn(1); done(); return { stop() {} }; }
      let t0, alive = true;
      const tick = t => {
        if (!alive) return; t0 ??= t; const k = Math.min(1, (t - t0) / ms);
        fn(k < .5 ? 2 * k * k : 1 - (2 - 2 * k) ** 2 / 2); k < 1 ? requestAnimationFrame(tick) : done();
      };
      requestAnimationFrame(tick);
      return { stop() { alive = false; } };
    }
    at(e) {
      const m = this.el.getScreenCTM().inverse(), p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
      return [p.x, p.y];
    }
    drag(node, fn, { where, step = 5, label = 'Drag, or use the arrow keys' } = {}) {
      const el = node.el; el.classList.add('grab');
      if (where) {
        el.setAttribute('tabindex', 0); el.setAttribute('role', 'slider'); el.setAttribute('aria-label', label); el.setAttribute('aria-valuenow', 0);
        el.addEventListener('keydown', e => {
          const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
          if (d) { e.preventDefault(); const [x, y] = where(); fn(x + d[0], y + d[1]); }
        });
      }
      el.addEventListener('pointerdown', e => {
        e.preventDefault(); el.setPointerCapture(e.pointerId);
        const mv = e => fn(...this.at(e)), up = () => { el.removeEventListener('pointermove', mv); el.removeEventListener('pointerup', up); el.removeEventListener('pointercancel', up); };
        el.addEventListener('pointermove', mv); el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up); mv(e);
      });
      return node;
    }
    plot(s, { x, y, box = [36, 16, 308, 200], xt = 5, yt = 5, xl, yl, fx = v => v, fy = v => v, axes = true, log } = {}) {
      const [L, T, W, H] = box, lg = Math.log10, sx = log && log.includes('x'), sy = log && log.includes('y');
      const X = v => L + (sx ? (lg(v) - lg(x[0])) / (lg(x[1]) - lg(x[0])) : (v - x[0]) / (x[1] - x[0])) * W;
      const Y = v => T + H - (sy ? (lg(v) - lg(y[0])) / (lg(y[1]) - lg(y[0])) : (v - y[0]) / (y[1] - y[0])) * H;
      const pow = ([a, b]) => { const o = []; for (let k = Math.ceil(lg(a) - 1e-9); k <= lg(b) + 1e-9; k++) o.push(10 ** k); return o; };
      const g = s.g(), clip = 'c' + Math.random().toString(36).slice(2);
      const cp = new Layer(g.add('clipPath', { id: clip }).el); cp.rect(L - 1, T - 1, W + 2, H + 2, { fill: 'ink' });
      if (axes) {
        const x0 = sy || y[0] > 0 || y[1] < 0 ? T + H : Y(0), y0 = sx || x[0] > 0 || x[1] < 0 ? L : X(0);
        g.line(L, x0, L + W, x0, { stroke: 'pencil', w: 1.2 }); g.line(y0, T, y0, T + H, { stroke: 'pencil', w: 1.2 });
        const at = (t, r, l) => (Array.isArray(t) ? t : t === 0 ? [] : l ? pow(r) : nice(r[0], r[1], t));
        const inner = x0 !== T + H || y0 !== L;
        for (const v of at(xt, x, sx)) if (!(inner && v === 0)) { g.line(X(v), x0, X(v), x0 + 4, { stroke: 'pencil', w: 1.2 }); g.text(X(v), x0 + 16, fx(v), { a: 'm', size: 11, fill: 'pencil' }); }
        for (const v of at(yt, y, sy)) if (!(inner && v === 0)) { g.line(y0 - 4, Y(v), y0, Y(v), { stroke: 'pencil', w: 1.2 }); g.text(y0 - 7, Y(v) + 4, fy(v), { a: 'e', size: 11, fill: 'pencil' }); }
        if (xl) g.text(L + W, T + H + 30, xl, { a: 'e', size: 12, fill: 'pencil' });
        if (yl) g.text(L + 4, T - 4, yl, { size: 12, fill: 'pencil' });
      }
      const layer = () => { const l = g.g(); l.el.setAttribute('clip-path', `url(#${clip})`); return l; };
      const base = layer(), dstr = p => p.map((q, i) => `${i ? 'L' : 'M'}${X(q[0]).toFixed(2)} ${Math.max(-999, Math.min(9999, Y(q[1]))).toFixed(2)}`).join('');
      const sample = (fn, n = 160) => Array.from({ length: n + 1 }, (_, i) => { const v = sx ? x[0] * (x[1] / x[0]) ** (i / n) : x[0] + (x[1] - x[0]) * i / n; return [v, fn(v)]; }).filter(p => Number.isFinite(p[1]));
      return {
        X, Y, g, layer, ix: p => x[0] + (p - L) / W * (x[1] - x[0]), iy: p => y[0] + (T + H - p) / H * (y[1] - y[0]),
        curve(pts, a, on = base) { const n = on.path(dstr(pts), { stroke: 'blue', w: 2, ...a }); n.to = q => n.set({ d: dstr(q) }); return n; },
        fn(fn, a, on = base) { const n = on.path(dstr(sample(fn)), { stroke: 'blue', w: 2, ...a }); n.to = h => n.set({ d: dstr(sample(h)) }); return n; },
        dot(px, py, a, on = g) { const n = on.circle(X(px), Y(py), (a && a.r) || 4, { fill: 'blue', ...a }); n.to = (u, v) => n.set({ cx: X(u), cy: Y(v) }); return n; },
        seg(x1, y1, x2, y2, a, on = base) { const n = on.line(X(x1), Y(y1), X(x2), Y(y2), a); n.to = (a1, b1, a2, b2) => n.set({ x1: X(a1), y1: Y(b1), x2: X(a2), y2: Y(b2) }); return n; },
        bar(px, py, wd, a, on = base) { const y0 = Math.max(0, y[0]), t = Math.min(Y(py), Y(y0)); return on.rect(X(px) - wd / 2, t, wd, Math.abs(Y(py) - Y(y0)), { fill: 'blue-w', stroke: 'blue', w: 1.2, ...a }); },
      };
    }
  }

  const all = {};
  globalThis.fig = (name, draw) => { all[name] = draw; };
  globalThis.mix = (c, t, base = 'paper') => `color-mix(in srgb, var(--${c}) ${Math.round(Math.max(0, Math.min(1, t)) * 100)}%, var(--${base}))`;
  globalThis.rand = (seed = 1) => { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
  globalThis.gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  globalThis.fmt = (v, d = 2) => (Object.is(+v.toFixed(d), -0) ? 0 : v).toFixed(d);
  globalThis.commas = v => Math.round(v).toLocaleString('en-GB');
  document.addEventListener('DOMContentLoaded', () => {
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return; io.unobserve(e.target);
      const draw = all[e.target.dataset.fig]; if (draw) draw(new Figure(e.target)); else console.error('No figure called', e.target.dataset.fig);
    }), { rootMargin: '600px 0px' });
    document.querySelectorAll('figure[data-fig]').forEach(el => io.observe(el));
  });
})();
