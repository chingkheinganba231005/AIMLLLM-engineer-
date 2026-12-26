/* Everything on a chapter page that is not a figure:
   the quiz, the step-by-step code player, the Run buttons and the reading record. */
(() => {
  const $ = (s, el = document) => [...el.querySelectorAll(s)];
  const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  const store = {
    get() { try { return JSON.parse(localStorage.getItem('read') || '[]'); } catch { return []; } },
    add(slug) { try { localStorage.setItem('read', JSON.stringify([...new Set([...store.get(), slug])])); } catch {} },
  };
  const slug = document.body.dataset.slug;

  /* Quiz. A chapter counts as read once every question has been answered correctly. */
  const quiz = $('.q');
  quiz.forEach(q => $('.opt', q).forEach(b => b.addEventListener('click', () => {
    const ok = b.dataset.ok === '1', why = b.nextElementSibling;
    b.classList.add(ok ? 'yes' : 'no'); b.setAttribute('aria-expanded', true);
    if (why) why.hidden = false;
    if (ok) { q.dataset.done = 1; if (quiz.every(x => x.dataset.done)) store.add(slug); }
  })));

  /* Code player. The steps were recorded when the book was built. */
  $('.trace').forEach(el => {
    const { steps, out } = JSON.parse($('script', el)[0].textContent), lines = $('.ln', el);
    const names = $('.names', el)[0], screen = $('.out', el)[0], bar = $('.bar', el)[0];
    let i = 0;
    const back = make('button', { className: 'btn', type: 'button', textContent: 'Back', onclick: () => go(i - 1) });
    const next = make('button', { className: 'btn', type: 'button', textContent: 'Next', onclick: () => go(i + 1) });
    const count = make('span', { className: 'count' });
    bar.append(back, next, count);
    const flat = s => new Map(s[1].flatMap(([fn, vars], k) => vars.map(([n, v]) => [k + fn + n, v])));
    const go = k => {
      i = Math.max(0, Math.min(steps.length - 1, k));
      const [line, frames, upto, back_] = steps[i], old = i ? flat(steps[i - 1]) : new Map();
      lines.forEach((l, j) => l.classList.toggle('on', j + 1 === line));
      names.replaceChildren(...frames.filter(f => f[1].length || f[0]).map(([fn, vars], d) => make('div', { className: 'frame' },
        ...(fn ? [make('span', { className: 'fn', textContent: `Inside ${fn}: ` })] : []),
        ...vars.map(([n, v]) => make('span', { className: 'v' + (old.get(d + fn + n) !== v ? ' new' : '') }, make('i', { textContent: n + ' ' }), make('b', { textContent: v }))))),
        ...(back_ != null ? [make('div', { className: 'fn', textContent: `Hands back ${back_}` })] : []));
      screen.textContent = out.slice(0, upto).replace(/\n$/, '');
      count.textContent = line ? `Step ${i + 1} of ${steps.length}. The marked line runs next.` : `Step ${i + 1} of ${steps.length}. The program has finished.`;
      back.disabled = !i; next.disabled = i === steps.length - 1;
    };
    go(0);
  });

  /* Run buttons. Cells on a page share their variables, so running one also runs
     any earlier cell that has not been run yet. */
  const cells = $('.cell[data-kind]');
  let worker, now;
  const here = document.currentScript.src;
  const boot = () => {
    const from = document.documentElement.dataset.pyodide;
    worker = new Worker(new URL('py-worker.js' + (from ? '?from=' + from : ''), here), { type: 'module' });
    worker.onmessage = ({ data }) => {
      if (!now) return;
      if (data.state) now.say(data.state === 'loading' ? 'Fetching a library. The first time takes a few seconds.' : 'Running');
      if (data.out) { now.text += data.out; now.screen.textContent = now.text.replace(/\n$/, ''); }
      if (data.done) { if (data.fail) now.screen.textContent = 'Python could not start here. Check your connection and try again.\n' + data.fail; now.end(data.ok); }
    };
    worker.onerror = () => { if (now) { now.screen.textContent = 'Python could not start in this browser. A newer version of Chrome, Safari or Firefox will run it.'; now.end(false); } };
  };
  const cells_ = cells.map(el => {
    const code = $('code', el)[0], screen = $('.out', el)[0], bar = $('.bar', el)[0], first = code.textContent;
    const say = make('span'), run = make('button', { className: 'btn', type: 'button', textContent: 'Run' });
    const undo = make('button', { className: 'link', type: 'button', textContent: 'Undo my changes', hidden: true });
    bar.append(run, say, undo);
    const c = { el, screen, run, say: t => { say.textContent = t; }, text: '', done: false, kind: el.dataset.kind, code: () => code.innerText.replace(/\u00a0/g, ' ').replace(/\n$/, '') };
    const paint = () => { const t = c.code(); code.innerHTML = highlight(t, c.kind); undo.hidden = t === first.replace(/\n$/, ''); };
    code.addEventListener('blur', paint);
    code.addEventListener('input', () => { undo.hidden = false; });
    code.addEventListener('keydown', e => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); go(c); }
      else if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); document.execCommand('insertText', false, '    '); }
      else if (e.key === 'Enter') {
        e.preventDefault();
        const sel = getSelection(), r = sel.getRangeAt(0).cloneRange(); r.setStart(code, 0);
        const line = r.toString().split('\n').pop(), pad = line.match(/^\s*/)[0] + (/:\s*$/.test(line) ? '    ' : '');
        document.execCommand('insertText', false, '\n' + pad);
      }
    });
    undo.addEventListener('click', () => { code.innerHTML = highlight(first, c.kind); undo.hidden = true; });
    run.addEventListener('click', () => (now ? stop() : go(c)));
    return c;
  });
  const one = c => new Promise(res => {
    if (!worker) { boot(); c.say('Starting Python. The first time takes a few seconds.'); } else c.say('Running');
    c.text = ''; c.screen.textContent = ''; c.run.textContent = 'Stop'; now = c;
    c.end = ok => { now = null; c.run.textContent = 'Run'; c.say(''); c.done = true; if (!c.screen.textContent && ok) c.say('Finished. This code prints nothing.'); res(ok || c.el.dataset.err === '1'); };
    worker.postMessage({ kind: c.kind, code: c.code() });
  });
  const go = async c => { for (const x of cells_.slice(0, cells_.indexOf(c)).filter(x => !x.done).concat(c)) if (!await one(x)) break; };
  const stop = () => {
    const c = now; worker.terminate(); worker = null; cells_.forEach(x => { x.done = false; });
    c.end(false); c.done = false; c.say('Stopped.');
  };

  /* Contents page: tick what has been read and point at the next chapter. */
  if (document.body.classList.contains('home')) {
    const read = store.get(), rows = $('.toc li[data-slug]');
    rows.forEach(li => { if (read.includes(li.dataset.slug)) li.append(make('span', { className: 'done', textContent: 'Read' })); });
    const left = rows.find(li => !read.includes(li.dataset.slug)), a = $('.start a')[0];
    if (read.length && left) { a.href = left.querySelector('a').href; a.textContent = 'Carry on with chapter ' + left.dataset.n; }
  }
})();
