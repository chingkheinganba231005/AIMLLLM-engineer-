/* Everything on a chapter page that is not a figure: the quiz, the step-by-step code player,
   the Run buttons, the tasks and question lists, and the record of what has been read or solved. */
(() => {
  const $ = (s, el = document) => [...el.querySelectorAll(s)];
  const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  // Lists of names that stay in this browser: "read" chapters, "solved" tasks, "ticked" and "known" questions.
  const store = {
    get(list) { try { return JSON.parse(localStorage.getItem(list) || '[]'); } catch { return []; } },
    set(list, name, yes = true) { try { const s = new Set(store.get(list)); yes ? s.add(name) : s.delete(name); localStorage.setItem(list, JSON.stringify([...s])); } catch {} },
  };
  const slug = document.body.dataset.slug;

  /* Quiz. A chapter counts as read once every question has been answered correctly. */
  const quiz = $('.q');
  quiz.forEach(q => $('.opt', q).forEach(b => b.addEventListener('click', () => {
    const ok = b.dataset.ok === '1', why = b.nextElementSibling;
    b.classList.add(ok ? 'yes' : 'no'); b.setAttribute('aria-expanded', true);
    if (why) why.hidden = false;
    if (ok) { q.dataset.done = 1; if (quiz.every(x => x.dataset.done)) store.set('read', slug); }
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
     any earlier cell that has not been run yet. The cells whose button was pressed
     are in "wanted", and the one that is running is "now". */
  const here = document.currentScript.src;
  let worker, now, state, wanted = [];
  const cells = $('.cell[data-kind]').map(el => {
    const code = $('code', el)[0], screen = $('.out', el)[0], bar = $('.bar', el)[0], first = code.textContent;
    const { kind, id } = el.dataset, lang = kind === 'task' ? 'py' : kind, tests = id ? $('script', el)[0].textContent : '';
    const note = make('span'), run = make('button', { className: 'btn', type: 'button', textContent: 'Run' });
    const undo = make('button', { className: 'link', type: 'button', textContent: 'Undo my changes', hidden: true });
    bar.append(run, note, undo);
    const c = { screen, run, say: t => { note.textContent = t; }, text: '', done: false, kind, tests, id, fails: el.dataset.err === '1',
      // innerText is empty as long as an answer is folded away
      code: () => (el.closest('details:not([open])') ? code.textContent : code.innerText).replace(/\u00a0/g, ' ').replace(/\n$/, '') };
    const paint = () => { const t = c.code(); code.innerHTML = highlight(t, lang); undo.hidden = t === first.replace(/\n$/, ''); };
    // what a reader has written for a task is still there on the next day
    const keep = t => { try { t === null ? localStorage.removeItem('code:' + id) : localStorage.setItem('code:' + id, t); } catch {} };
    if (id) { let old = null; try { old = localStorage.getItem('code:' + id); } catch {} if (old !== null) { code.textContent = old; paint(); } }
    code.addEventListener('blur', paint);
    code.addEventListener('input', () => { undo.hidden = false; if (id) keep(c.code()); });
    code.addEventListener('keydown', e => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); if (c !== now && !wanted.includes(c)) press(c); }
      else if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); document.execCommand('insertText', false, '    '); }
      else if (e.key === 'Enter') {
        e.preventDefault();
        const sel = getSelection(), r = sel.getRangeAt(0).cloneRange(); r.setStart(code, 0);
        const line = r.toString().split('\n').pop(), pad = line.match(/^\s*/)[0] + (/:\s*$/.test(line) ? '    ' : '');
        document.execCommand('insertText', false, '\n' + pad);
      }
    });
    undo.addEventListener('click', () => { code.innerHTML = highlight(first, lang); undo.hidden = true; if (id) keep(null); });
    run.addEventListener('click', () => press(c));
    return c;
  });

  /* Tell the reader what is going on, also next to the button that was pressed. */
  const show = (t = state) => {
    state = t;
    cells.forEach((c, i) => {
      const waits = wanted.includes(c);
      c.run.textContent = c === now || waits ? 'Stop' : 'Run';
      if (c === now) c.say(t);
      else if (waits) c.say(t !== 'Running' ? t : c.id || now?.id ? 'Waiting for the other code to finish' : cells.indexOf(now) < i ? 'Running the code above first' : 'Waiting for the code below');
    });
  };

  /* An endless loop can print a million lines, and the page has to survive that. */
  const cut = t => (t.length > 30000 || t.split('\n').length > 400
    ? 'There is too much output.\nThis is only the end of it.\n' + t.slice(-30000).split('\n').slice(-101).join('\n') : t);

  const boot = () => {
    const from = document.documentElement.dataset.pyodide;
    const w = worker = new Worker(new URL('py-worker.js?v=308a18fe&' + (from ? 'from=' + from : ''), here), { type: 'module' });
    w.onmessage = ({ data }) => {
      if (w !== worker || !now) return;
      if (data.say) { show(data.say); if (data.say === 'Running') now.screen.textContent = ''; }
      if (data.out) { now.text = cut(now.text + data.out); now.screen.textContent = now.text.replace(/\n$/, ''); }
      if (data.quit) quit(data.quit);
      if (data.done) now.end(data.ok || now.fails, data.ok && !now.text ? 'Finished. This code prints nothing.' : '');
    };
    w.onerror = () => { if (w === worker) quit('Python could not start in this browser. A newer version of Chrome, Safari or Firefox will run it.'); };
  };

  /* Python is gone, and everything that the cells had stored is gone with it. */
  const quit = t => {
    worker.terminate(); worker = null;
    cells.forEach(c => { c.done = false; });
    wanted.forEach(c => c.say(t)); wanted = [];
    if (now) now.end(false, t);
  };

  const one = c => new Promise(end => {
    now = c; c.text = '';
    c.end = (ok, t) => { now = null; c.say(t); end(ok); };
    const first = !worker;
    if (first) boot();
    show(first ? 'Starting Python. The first time takes a few seconds.' : 'Running');
    worker.postMessage({ kind: c.kind, code: c.code(), tests: c.tests });
  });

  const press = async c => {
    if (c === now || c === wanted[0]) return quit('Stopped.');
    if (wanted.includes(c)) { wanted = wanted.filter(x => x !== c); c.say(''); return show(); }
    wanted.push(c);
    if (now) return show();
    while (wanted.length) {
      // a task stands on its own, and every other cell needs the cells above it
      const c = wanted[0], next = c.id ? c : cells.slice(0, cells.indexOf(c)).find(x => !x.done && !x.id) || c;
      next.done = await one(next);
      if (next.id && next.done) { store.set('solved', next.id); marks(); }
      if (!next.id && !next.done) { wanted.forEach(x => { if (x !== next && !x.id) x.say('Something above went wrong, so this code did not run.'); }); wanted = wanted.filter(x => x.id); }
      wanted = wanted.filter(x => x !== next);
      show();
    }
  };

  /* Tasks that have been solved, questions that have been ticked, and how many there are. */
  const marks = () => {
    const solved = store.get('solved'), ticked = store.get('ticked');
    $('.task').forEach(t => { const s = $('summary', t)[0], yes = solved.includes(slug + '/' + t.id); if (yes && !$('.done', s).length) s.append(make('span', { className: 'done', textContent: 'Solved' })); });
    $('.leet input').forEach(b => { b.checked = ticked.includes(b.dataset.id); });
    $('.progress').forEach(p => {
      const count = set => { const all = $(`.leet input[data-set=${set}]`); return [all.filter(b => b.checked).length, all.length]; };
      if (p.dataset.of === 'leet') { const [a, n] = count('first'), [b, m] = count('later'); p.textContent = `You have ticked ${a} of the first ${n}` + (b ? `, and ${b} of the ${m} for later.` : '.'); }
      else { const n = $('.task').length; p.textContent = `You have solved ${$('.task').filter(t => solved.includes(slug + '/' + t.id)).length} of ${n}.`; }
    });
  };
  $('.leet input').forEach(b => b.addEventListener('change', () => { store.set('ticked', b.dataset.id, b.checked); marks(); }));
  marks();

  /* Draws one of the questions on the page at random. The most important ones come first, and those that the reader knows are left out. */
  $('.draw').forEach(el => {
    const all = $('.qa').map(d => ({ d, name: slug + '/' + d.dataset.q, first: 'first' in d.dataset }));
    const ask = make('p', { className: 'asked' }), answer = make('div', { hidden: true }), bar = make('div', { className: 'bar' }), count = make('span');
    const button = (t, fn) => make('button', { className: 'btn', type: 'button', textContent: t, onclick: fn });
    let last;
    const draw = () => {
      const known = store.get('known'), left = all.filter(q => !known.includes(q.name)), top = left.filter(q => q.first), of = top.length ? top : left, pool = of.filter(q => q !== last || of.length === 1);
      count.textContent = `You know ${all.length - left.length} of ${all.length}.`;
      answer.hidden = true;
      if (!left.length) { ask.textContent = 'You know the answers to all the questions on this page.'; bar.replaceChildren(button('Begin again', () => { all.forEach(q => store.set('known', q.name, false)); draw(); }), count); return; }
      const q = last = pool[Math.floor(Math.random() * pool.length)];
      ask.innerHTML = $('summary', q.d)[0].innerHTML; $('.level', ask).forEach(e => e.remove()); answer.innerHTML = $('div', q.d)[0].innerHTML;
      bar.replaceChildren(button('Show the answer', () => {
        answer.hidden = false;
        bar.replaceChildren(button('I knew it', () => { store.set('known', q.name); draw(); }), button('Ask me again later', draw), count);
      }), count);
    };
    el.append(ask, answer, bar); draw();
  });

  /* A link can point to a task or a question that is folded away. */
  const unfold = () => { let d; try { d = location.hash && document.querySelector(location.hash); } catch {} for (let e = d; e; e = e.parentElement) if (e.tagName === 'DETAILS') e.open = true; if (d) d.scrollIntoView(); };
  addEventListener('hashchange', unfold); unfold();

  /* Contents page: tick what has been read and point at the next chapter. */
  if (document.body.classList.contains('home')) {
    const read = store.get('read'), rows = $('.toc li[data-slug]');
    rows.forEach(li => { if (read.includes(li.dataset.slug)) li.append(make('span', { className: 'done', textContent: 'Read' })); });
    const left = rows.find(li => !read.includes(li.dataset.slug)), a = $('.start a')[0];
    if (read.length && left) { a.href = left.querySelector('a').href; a.textContent = 'Carry on with chapter ' + left.dataset.n; }
  }
})();
