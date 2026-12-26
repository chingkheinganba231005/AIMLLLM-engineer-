fig('shell', f => {
  const root = { home: { leima: { 'notes.txt': 'buy rice\ncall Sana\nbuy oil\n', photos: { 'market.jpg': '', 'river.jpg': '' }, project: { 'log.txt': 'step 1 ok\nstep 2 error\nstep 3 ok\nstep 4 error\n', 'train.py': 'print("training")\n', data: { 'marks.csv': 'Tomba,58\nLeima,84\nSana,71\n' } } } } };
  let here = ['home', 'leima'];
  const isDir = x => x && typeof x === 'object';
  const walk = p => {
    const out = p.startsWith('/') ? [] : p.startsWith('~') ? ['home', 'leima'] : [...here];
    for (const q of p.replace(/^~/, '').split('/')) if (q === '..') out.pop(); else if (q && q !== '.') out.push(q);
    return out;
  };
  const get = p => walk(p).reduce((d, k) => (isDir(d) && Object.hasOwn(d, k) ? d[k] : undefined), root);
  const put = (p, v) => { const w = walk(p), n = w.pop(), d = w.reduce((a, k) => a && a[k], root); if (!isDir(d) || !n) throw `cannot write to ${p}`; v === undefined ? delete d[n] : d[n] = v; };
  const read = (a, inp) => { if (!a.length) { if (inp == null) throw 'give me a file name'; return inp; } return a.map(p => { const v = get(p); if (v === undefined) throw `${p}: No such file or directory`; if (isDir(v)) throw `${p}: Is a directory`; return v; }).join(''); };
  const lines = t => t.replace(/\n$/, '').split('\n'), join = l => (l.length ? l.join('\n') + '\n' : '');
  const into = (to, from) => (isDir(get(to)) ? to.replace(/\/$/, '') + '/' + from.split('/').filter(Boolean).pop() : to);
  const cmd = {
    pwd: () => '/' + here.join('/') + '\n', whoami: () => 'leima\n',
    ls: a => { const n = a.filter(x => x[0] !== '-')[0] || '.', d = get(n); if (d === undefined) throw `${n}: No such file or directory`; return isDir(d) ? join(Object.keys(d).sort().map(k => k + (isDir(d[k]) ? '/' : ''))) : n + '\n'; },
    cd: a => { const w = a[0] || '~', d = get(w); if (d === undefined) throw `${w}: No such file or directory`; if (!isDir(d)) throw `${w}: Not a directory`; here = walk(w); return ''; },
    cat: read, sort: (a, i) => join(lines(read(a, i)).sort()), echo: a => a.join(' ') + '\n',
    head: (a, i) => join(lines(read(a.filter(x => !/^-|^\d+$/.test(x)), i)).slice(0, +(a.join(' ').match(/\d+/) || [10])[0])),
    tail: (a, i) => join(lines(read(a.filter(x => !/^-|^\d+$/.test(x)), i)).slice(-(a.join(' ').match(/\d+/) || [10])[0])),
    wc: (a, i) => { const t = read(a.filter(x => x[0] !== '-'), i); return `${t ? lines(t).length : 0}\n`; },
    grep: (a, i) => { const [w, ...r] = a.filter(x => x[0] !== '-'); if (!w) throw 'give me a word to look for'; return join(lines(read(r, i)).filter(l => l.includes(w))); },
    mkdir: a => { a.filter(x => x[0] !== '-').forEach(p => { if (get(p)) throw `${p}: File exists`; put(p, {}); }); return ''; },
    touch: a => { a.forEach(p => get(p) === undefined && put(p, '')); return ''; },
    rm: a => { const r = a.some(x => /^-.*r/.test(x)); a.filter(x => x[0] !== '-').forEach(p => { const v = get(p); if (v === undefined) throw `${p}: No such file or directory`; if (isDir(v) && !r) throw `${p}: Is a directory`; put(p); }); return ''; },
    cp: a => { const [x, y] = a.filter(z => z[0] !== '-'), v = get(x || ''); if (v === undefined || !y) throw `${x || 'cp'}: No such file or directory`; put(into(y, x), structuredClone(v)); return ''; },
    mv: a => { const [x, y] = a, v = get(x || ''); if (v === undefined || !y) throw `${x || 'mv'}: No such file or directory`; const t = into(y, x); put(x); put(t, v); return ''; },
    python: a => { read(a.slice(0, 1)); return a[0].endsWith('train.py') ? 'training\n' : ''; }, help: () => Object.keys(cmd).sort().join(' ') + '\n', clear: () => { box.querySelectorAll('p').forEach(p => p.remove()); return ''; },
  };
  const run = text => {
    const [, main, mode, file] = text.match(/^(.*?)(?:\s*(>>?)\s*(\S+))?\s*$/); let data = null;
    for (const part of main.split('|')) {
      const [name, ...args] = (part.match(/"[^"]*"|'[^']*'|\S+/g) || []).map(w => w.replace(/^["']|["']$/g, ''));
      if (!name) return ''; if (!Object.hasOwn(cmd, name)) throw `${name}: command not found (type help to see what this small shell knows)`;
      const wide = args.flatMap(x => (x.includes('*') && name !== 'grep' ? Object.keys(get('.')).filter(k => new RegExp('^' + x.replace(/\./g, '\\.').replace(/\*/g, '.*') + '$').test(k)) : [x]));
      try { data = cmd[name](wide, data); } catch (e) { throw typeof e === 'string' ? `${name}: ${e}` : 'something went wrong'; }
    }
    if (mode) { put(file, (mode === '>>' ? get(file) || '' : '') + data); return ''; }
    return data;
  };
  const box = document.createElement('div'); box.className = 'term';
  const row = document.createElement('label'), pr = document.createElement('span'), inp = document.createElement('input'); pr.className = 'p';
  Object.assign(inp, { spellcheck: false, autocomplete: 'off', enterKeyHint: 'go' }); inp.setAttribute('autocapitalize', 'off'); inp.setAttribute('aria-label', 'Type a command'); row.append(pr, inp); box.append(row); f.stage.append(box);
  const prompt = () => { pr.textContent = (here.join('/') === 'home/leima' ? '~' : here.length > 2 && here[1] === 'leima' ? '~/' + here.slice(2).join('/') : '/' + here.join('/')) + ' $'; };
  const line = (t, c, before) => { const p = document.createElement('p'); if (before) { const b = document.createElement('span'); b.className = 'p'; b.textContent = before + ' '; p.append(b); } p.append(t); if (c) p.className = c; row.before(p); };
  const old = []; let at = 0;
  inp.addEventListener('keydown', e => {
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); at = Math.max(0, Math.min(old.length, at + (e.key === 'ArrowUp' ? -1 : 1))); inp.value = old[at] || ''; }
    if (e.key !== 'Enter') return; e.preventDefault();
    const t = inp.value.trim(); inp.value = ''; line(t, '', pr.textContent); if (t) old.push(t); at = old.length;
    try { const o = run(t); if (o) line(o.replace(/\n$/, '')); } catch (x) { line(String(x), 'e'); }
    prompt(); box.scrollTop = box.scrollHeight;
  });
  prompt();
});

fig('tunnel', f => {
  const s = f.svg(170);
  s.box(12, 34, 116, 96, '', { stroke: 'blue', fill: 'blue-w' }); s.text(70, 26, 'your laptop', { a: 'm', bold: 1 }); s.box(24, 46, 92, 28, 'browser', {}); s.text(70, 104, 'door 8888', { a: 'm', size: 12 });
  s.box(232, 34, 116, 96, '', { stroke: 'amber', fill: 'amber-w' }); s.text(290, 26, 'far machine', { a: 'm', bold: 1 }); s.box(244, 46, 92, 28, 'notebook', {}); s.text(290, 104, 'door 8888', { a: 'm', size: 12 });
  s.rect(116, 88, 128, 26, { fill: 'paper', stroke: 'ink', w: 1.5, r: 13 }); s.text(180, 132, 'SSH tunnel', { a: 'm', size: 12, fill: 'pencil' });
  const d = s.circle(130, 101, 6, { fill: 'green' });
  f.loop((dt, t) => { const k = t % 3 / 1.5; d.set({ cx: 128 + 104 * (k < 1 ? k : 2 - k), fill: k < 1 ? 'blue' : 'green' }); });
});
