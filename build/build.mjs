/* Turns chapters/*.md into the website in docs/.
   Usage: node build/build.mjs            build everything
          node build/build.mjs some-slug  build those chapters and the contents page
   Code cells marked "run", "trace" or "torch" are run with Python and their real
   output is stored in build/outputs, so rebuilding does not need to run them again.
   The answers to the tasks are checked in the same way. */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import MarkdownIt from 'markdown-it';
import katex from 'katex';
import '../site/js/highlight.js';

const root = path.resolve(import.meta.dirname, '..'), at = (...p) => path.join(root, ...p);
const read = p => fs.readFileSync(p, 'utf8');
const write = (p, s) => { fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, s); };
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const book = JSON.parse(read(at('book.json')));
const leet = JSON.parse(read(at('build/leetcode.json')));
const chapters = book.parts.flatMap((p, i) => p.chapters.map(([slug, title]) => ({ slug, title, part: i })));
chapters.forEach((c, i) => { c.n = i + 1; c.ready = fs.existsSync(at('chapters', c.slug + '.md')); });
const find = s => chapters.find(c => c.slug === s) || (() => { throw new Error('No chapter called ' + s); })();

const tex = (s, display) => katex.renderToString(s, { displayMode: display, throwOnError: true, strict: false });
const slugify = s => s.toLowerCase().replace(/<[^>]+>/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const md = new MarkdownIt({ html: true });
let page;

md.inline.ruler.before('escape', 'math', (st, silent) => {
  if (st.src[st.pos] !== '$' || /\s/.test(st.src[st.pos + 1] || ' ')) return false;
  let e = st.pos + 1;
  while ((e = st.src.indexOf('$', e)) > 0 && (st.src[e - 1] === '\\' || /\s/.test(st.src[e - 1]))) e++;
  if (e < 0) return false;
  if (!silent) st.push('html_inline', '', 0).content = tex(st.src.slice(st.pos + 1, e), false);
  st.pos = e + 1;
  return true;
});
md.inline.ruler.before('link', 'chapterlink', (st, silent) => {
  const m = /^\[\[([\w-]+)(?:\|([^\]]+))?\]\]/.exec(st.src.slice(st.pos));
  if (!m) return false;
  if (!silent) {
    const c = find(m[1]), t = esc(m[2] || 'chapter ' + c.n);
    st.push('html_inline', '', 0).content = c.ready ? `<a href="${c.slug}.html">${t}</a>` : t;
  }
  st.pos += m[0].length;
  return true;
});
md.inline.ruler.before('emphasis', 'term', (st, silent) => {
  const m = /^==([^=]+)==/.exec(st.src.slice(st.pos));
  if (!m) return false;
  if (!silent) {
    const id = 'term-' + slugify(m[1]);
    page.terms.push([m[1], id]);
    st.push('html_inline', '', 0).content = `<dfn id="${id}">${esc(m[1])}</dfn>`;
  }
  st.pos += m[0].length;
  return true;
});
md.renderer.rules.table_open = () => '<div class="table"><table>';
md.renderer.rules.table_close = () => '</table></div>';
md.renderer.rules.heading_open = (t, i) => `<${t[i].tag} id="${slugify(t[i + 1].content)}">`;

function split(src) {
  const lines = src.split('\n'), out = [];
  let text = [];
  const flush = () => { if (text.join('').trim()) out.push({ type: 'md', body: text.join('\n') }); text = []; };
  const until = (i, stop) => { const b = []; while (!stop(lines[i])) { if (i >= lines.length) throw new Error('A block is never closed: ' + b[0]); b.push(lines[i++]); } return [b.join('\n'), i]; };
  for (let i = 0, m; i < lines.length; i++) {
    const l = lines[i];
    if ((m = /^```(\S+)\s*(.*)$/.exec(l))) { flush(); let body; [body, i] = until(i + 1, x => x === '```'); out.push({ type: 'code', lang: m[1], opts: m[2].split(/\s+/), body }); }
    else if ((m = /^:::\s*(\w+)\s*(.*)$/.exec(l))) { flush(); let body; [body, i] = until(i + 1, x => x === ':::'); out.push({ type: m[1], arg: m[2], body, kids: ['try', 'aside', 'task'].includes(m[1]) ? body.split(/^---$/m).map(split) : [] }); }
    else if (l.startsWith('$$')) { flush(); let body; if (l.length > 4 && l.endsWith('$$')) body = l.slice(2, -2); else { [body, i] = until(i + 1, x => x.trim() === '$$'); body = l.slice(2) + '\n' + body; } out.push({ type: 'math', body }); }
    else text.push(l);
  }
  flush();
  return out;
}

const isCell = b => b.type === 'code' && b.opts.some(o => ['run', 'trace', 'torch', 'made'].includes(o));
const walk = bs => bs.flatMap(b => (b.kids?.length ? b.kids.flatMap(walk) : [b]));

function runCells(slug, blocks) {
  const cells = walk(blocks).filter(isCell);
  if (!cells.length) return;
  const job = cells.map(b => { const from = b.opts.find(o => o.startsWith('from:')); const ranks = b.opts.find(o => o.startsWith('ranks:')); return { kind: b.opts.includes('trace') ? 'trace' : ranks ? 'ranks' : b.lang, code: b.body, ...(from && { first: +from.slice(5) }), ...(ranks && { ranks: +ranks.slice(6) }) }; });
  const hash = createHash('sha1').update(JSON.stringify(job)).digest('hex').slice(0, 12), file = at('build/outputs', slug + '.json');
  let saved = fs.existsSync(file) ? JSON.parse(read(file)) : {};
  if (saved.hash !== hash) {
    const r = spawnSync(process.env.PYTHON || 'python3', [at('build/run_cells.py')], { input: JSON.stringify(job), encoding: 'utf8', maxBuffer: 1 << 28, cwd: fs.mkdtempSync(path.join(os.tmpdir(), 'cells-')) });
    if (r.status !== 0) throw new Error(`Python failed in ${slug}\n${r.stderr.slice(-1500)}`);
    saved = { hash, results: JSON.parse(r.stdout) };
    cells.forEach((c, i) => { if (saved.results[i].ok === false && !c.opts.includes('err')) throw new Error(`A cell in ${slug} failed:\n${c.body}\n${saved.results[i].out}`); });
    write(file, JSON.stringify(saved));
  }
  cells.forEach((c, i) => { c.result = saved.results[i]; });
}

/* A task has a beginning for the reader, tests that stay hidden, and an answer. The tests are run on both,
   because the answer has to pass them and the unfinished beginning must not. */
function runTasks(slug, blocks) {
  const tasks = blocks.filter(b => b.type === 'task');
  if (!tasks.length) return;
  for (const t of tasks) {
    [t.id, t.title, t.level] = t.arg.split(/\s+\|\s+/);
    const part = (kid, name) => { const c = (kid || []).find(b => b.type === 'code' && b.opts.includes(name)); if (!c || !t.level) throw new Error(`The task ${t.id} has no ${name}`); return c.body; };
    t.start = part(t.kids[0], 'start'); t.tests = part(t.kids[0], 'test'); t.answer = part(t.kids[1], 'answer');
  }
  const job = tasks.flatMap(t => [t.start, t.answer].map(code => ({ kind: 'task', code, tests: t.tests })));
  const hash = createHash('sha1').update(JSON.stringify(job)).digest('hex').slice(0, 12), file = at('build/outputs', slug + '.tasks.json');
  if (fs.existsSync(file) && JSON.parse(read(file)).hash === hash) return;
  const r = spawnSync(process.env.PYTHON || 'python3', [at('build/run_cells.py')], { input: JSON.stringify(job), encoding: 'utf8', maxBuffer: 1 << 28, cwd: fs.mkdtempSync(path.join(os.tmpdir(), 'cells-')) });
  if (r.status !== 0) throw new Error(`Python failed in the tasks of ${slug}\n${r.stderr.slice(-1500)}`);
  const results = JSON.parse(r.stdout), wrong = tasks.flatMap((t, i) => [results[2 * i].ok && `The unfinished beginning of ${t.id} passes the tests.`, !results[2 * i + 1].ok && `The answer of ${t.id} fails.\n${results[2 * i + 1].out}`]).filter(Boolean);
  if (wrong.length) throw new Error(wrong.join('\n\n'));
  write(file, JSON.stringify({ hash, results: tasks.map((t, i) => [t.id, results[2 * i + 1].out]) }));
}

const codeHTML = (b, extra = '') => `<pre class="src" tabindex="0"><code${extra}>${highlight(b.body, b.lang)}</code></pre>`;
const editable = ' contenteditable="plaintext-only" spellcheck="false" autocapitalize="off"';
const kinds = {
  md: b => md.render(b.body),
  math: b => `<div class="math">${tex(b.body, true)}</div>`,
  aside: b => `<div class="aside">${render(b.kids[0])}</div>`,
  code(b) {
    const name = b.opts.find(o => o.startsWith('name:')), label = name ? `<p class="label">${esc(name.slice(5))}</p>` : '';
    if (b.opts.includes('trace')) {
      const lines = highlight(b.body, b.lang).split('\n').map(l => `<span class="ln">${l || ' '}</span>`).join('');
      return `<div class="trace">${label}<pre class="src" tabindex="0"><code>${lines}</code></pre><div class="bar"></div><div class="names"></div><pre class="out"></pre><script type="application/json">${JSON.stringify(b.result).replace(/</g, '\\u003c')}</script></div>`;
    }
    if (b.opts.includes('run')) return `<div class="cell" data-kind="${b.lang}"${b.opts.includes('err') ? ' data-err="1"' : ''}>${label}${codeHTML(b, editable)}<div class="bar"></div><pre class="out" aria-live="polite">${esc(b.result.out)}</pre></div>`;
    if (b.opts.includes('cuda') || b.opts.includes('made')) {
      const first = !page.torch, gpu = b.opts.includes('cuda'); page.torch = true;
      return (first ? `<p class="label">${gpu ? 'These programs need a graphics card from NVIDIA.' : b.lang === 'py' ? 'These programs start several processes at once, which a web page can\'t do.' : 'These programs have to be compiled first.'} <a href="https://colab.research.google.com/github/${book.repo}/blob/main/notebooks/${page.slug}.ipynb">Open this chapter's code in Google Colab</a>${gpu ? ', choose a GPU in the menu under "Change runtime type",' : ''} and run it there.</p>` : '')
        + `<div class="cell static">${label}${codeHTML(b)}${b.result?.out ? `<pre class="out">${esc(b.result.out)}</pre>` : ''}</div>`;
    }
    if (b.opts.includes('torch')) {
      const first = !page.torch; page.torch = true;
      return (first ? `<p class="label">PyTorch is too big to run inside a web page. <a href="https://colab.research.google.com/github/${book.repo}/blob/main/notebooks/${page.slug}.ipynb">Open this chapter's code in Google Colab</a> to run it yourself.</p>` : '')
        + `<div class="cell static">${label}${codeHTML(b)}${b.result.out ? `<pre class="out">${esc(b.result.out)}</pre>` : ''}</div>`;
    }
    if (b.lang === 'out') return `<pre class="out">${esc(b.body)}</pre>`;
    return `<div class="code">${label}<pre tabindex="0"><code>${highlight(b.body, b.lang)}</code></pre></div>`;
  },
  fig(b) { page.figs.push(b.arg.trim()); return `<figure data-fig="${b.arg.trim()}"><div class="stage"></div>${b.body.trim() ? `<figcaption>${md.renderInline(b.body.trim().replace(/\n/g, ' '))}</figcaption>` : ''}</figure>`; },
  task(b) {
    const text = b.kids[0].filter(x => !(x.opts?.includes('start') || x.opts?.includes('test'))), answer = b.kids[1].map(x => (x.opts?.includes('answer') ? { ...x, opts: [] } : x));
    return `<details class="task" id="${b.id}"><summary>${md.renderInline(b.title)} <span class="level">${b.level}</span></summary>${render(text)}<div class="cell" data-kind="task" data-id="${page.slug}/${b.id}">${codeHTML({ body: b.start, lang: 'py' }, editable)}<div class="bar"></div><pre class="out" aria-live="polite"></pre><script type="text/plain">${b.tests}</script></div><details><summary>Show one answer</summary>${render(answer)}</details></details>`;
  },
  leetcode(b) {
    const [first, later] = b.body.split(/^---$/m).map((part, i) => part.split('\n').filter(l => l.trim()).map(l => {
      const [n, words] = l.split(/\s+\|\s+/), q = leet[n];
      if (!q || !words) throw new Error('Bad LeetCode line: ' + l);
      page.leet.push(n);
      return `<li><label><input type="checkbox" data-set="${i ? 'later' : 'first'}" data-id="${n}" aria-label="I have solved it"></label><div><a href="https://leetcode.com/problems/${q[1]}/" target="_blank" rel="noopener">${n}. ${esc(q[0])}</a> <span class="level">${q[2]}</span><p>${md.renderInline(words)}</p></div></li>`;
    }));
    return `<ul class="leet">${first.join('')}</ul>${later ? `<details class="later"><summary>${later.length} more for later</summary><ul class="leet">${later.join('')}</ul></details>` : ''}`;
  },
  /* "Q. question | chapters" and the answer below it. "Q! " marks the questions to begin with. */
  ask: b => b.body.split(/^(?=Q[.!] )/m).filter(t => t.trim()).map(t => {
    const [head, ...a] = t.split('\n'), first = head[1] === '!', [q, where = ''] = head.slice(3).split(/\s+\|\s+/), more = where.split(/,\s*/).filter(Boolean).map(find);
    if (!a.join('').trim()) throw new Error('A question without an answer: ' + q);
    page.asked = (page.asked || 0) + 1;
    return `<details class="qa" data-q="${esc(q)}"${first ? ' data-first' : ''}><summary>${md.renderInline(q)}${first ? ' <span class="level">first</span>' : ''}</summary><div>${render(split(a.join('\n')))}${more.map(k => `<p class="more"><a href="${k.slug}.html">Chapter ${k.n}. ${esc(k.title)}</a></p>`).join('')}</div></details>`;
  }).join('\n'),
  progress: b => `<p class="progress" data-of="${b.arg.trim()}"></p>`,
  draw: () => '<div class="draw"></div>',
  try: b => `<section class="try"><h3>Try it yourself</h3>${render(b.kids[0])}${b.kids[1] ? `<details><summary>Show one answer</summary>${render(b.kids[1])}</details>` : ''}</section>`,
  quiz(b) {
    const qs = [];
    for (const l of b.body.split('\n').filter(x => x.trim())) {
      if (l.startsWith('Q. ')) qs.push({ q: l.slice(3), a: [] });
      else { const [t, why = ''] = l.slice(2).split(/\s+\|\s+/); if (!/^[+-] /.test(l) || !why) throw new Error('Bad quiz line: ' + l); qs.at(-1).a.push({ ok: l[0] === '+', t, why }); }
    }
    return `<section class="quiz"><h2>Check yourself</h2>${qs.map((x, i) => {
      if (x.a.filter(a => a.ok).length !== 1) throw new Error('Needs exactly one right answer: ' + x.q);
      const order = x.a.map(a => [createHash('md5').update(x.q + a.t).digest('hex'), a]).sort((p, r) => (p[0] < r[0] ? -1 : 1)).map(p => p[1]);
      return `<div class="q"><p>${i + 1}. ${md.renderInline(x.q)}</p><ul>${order.map(a => `<li><button type="button" class="opt" data-ok="${a.ok ? 1 : 0}">${md.renderInline(a.t)}</button><p class="why" hidden>${md.renderInline(a.why)}</p></li>`).join('')}</ul></div>`;
    }).join('')}</section>`;
  },
};
const render = blocks => blocks.map(b => { if (!kinds[b.type]) throw new Error('Unknown block ' + b.type); return kinds[b.type](b); }).join('\n');

/* The address of a file with a stamp that is made from its content, so that after an update no browser mixes old and new files. */
const stamp = f => f + '?v=' + createHash('sha1').update(read(at('docs', f))).digest('hex').slice(0, 8);
const icon = `data:image/svg+xml,${encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="5" fill="#fff"/><path d="M8 0v32M16 0v32M24 0v32M0 8h32M0 16h32M0 24h32" stroke="#cfdbe7"/><path d="M4 26 28 7" stroke="#ad6000" stroke-width="3" stroke-linecap="round"/><g fill="#1c5dc0"><circle cx="9" cy="20" r="3"/><circle cx="17" cy="18" r="3"/><circle cx="23" cy="8" r="3"/></g></svg>')}`;
const shell = ({ title, body, cls = '', slug = '', scripts = [], math }) => `<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(title)}</title><meta name="description" content="${esc(book.about)}">
<meta name="theme-color" content="#ffffff"><script src="${stamp('js/theme.js')}"></script>
<link rel="icon" href="${icon}"><link rel="preload" href="fonts/literata.woff2" as="font" type="font/woff2" crossorigin>
${math ? `<link rel="stylesheet" href="${stamp('css/katex.css')}">` : ''}<link rel="stylesheet" href="${stamp('css/book.css')}">
</head><body class="${cls}" data-slug="${slug}">
${body}
${['highlight', 'figure', ...scripts, 'book'].map(s => `<script src="${stamp(`js/${s}.js`)}" defer></script>`).join('')}
</body></html>
`;

function buildChapter(c) {
  const src = read(at('chapters', c.slug + '.md')), head = /^---\n([\s\S]*?)\n---\n/.exec(src);
  const meta = Object.fromEntries((head ? head[1] : '').split('\n').filter(Boolean).map(l => l.split(/:\s*/, 2)));
  page = { slug: c.slug, terms: [], figs: [], leet: [] };
  const blocks = split(src.slice(head ? head[0].length : 0));
  runCells(c.slug, blocks);
  runTasks(c.slug, blocks);
  const html = render(blocks), js = at('chapters', c.slug + '.js'), hasJs = fs.existsSync(js);
  const made = hasJs ? [...read(js).matchAll(/^\s*fig\('([\w-]+)'/gm)].map(m => m[1]) : [];
  if (page.leet.length && (new Set(page.leet).size !== page.leet.length || Object.keys(leet).some(n => !page.leet.includes(n)))) throw new Error('Each question in build/leetcode.json has to appear once');
  for (const f of page.figs) if (!made.includes(f)) throw new Error(`Figure ${f} is missing in ${c.slug}`);
  if (hasJs) write(at('docs/js/c', c.slug + '.js'), read(js));
  const needs = (meta.needs || '').split(/,\s*/).filter(Boolean).map(find);
  const next = chapters[c.n], prev = chapters.slice(0, c.n - 1).findLast(p => p.ready);
  const nav = `<nav class="after">${next ? (next.ready ? `<a class="nextlink" href="${next.slug}.html"><span>Next chapter</span><b>${esc(next.title)}</b></a>` : `<div class="nextlink"><span>Next chapter, coming soon</span><b>${esc(next.title)}</b></div>`) : '<a class="nextlink" href="index.html"><span>You have reached the end</span><b>Back to the contents</b></a>'}${prev ? `<a class="prev" href="${prev.slug}.html">Previous: ${esc(prev.title)}</a>` : ''}</nav>`;
  write(at('docs', c.slug + '.html'), shell({
    title: `${c.title} | ${book.title}`, slug: c.slug, math: html.includes('class="katex'), scripts: hasJs ? ['c/' + c.slug] : [],
    body: `<header class="top"><a href="index.html">Contents</a></header>\n<main>\n<h1><span class="n">${c.n}</span> ${esc(c.title)}</h1>\n${needs.length ? `<p class="needs">Read first: ${needs.map(k => (k.ready ? `<a href="${k.slug}.html">${esc(k.title)}</a>` : esc(k.title))).join(', ')}</p>` : ''}\n${html}\n</main>\n${nav}`,
  }));
  write(at('build/terms', c.slug + '.json'), JSON.stringify(page.terms));
  if (page.torch) {
    const src_ = s => s.split('\n').map((l, i, a) => l + (i < a.length - 1 ? '\n' : ''));
    const cells = [{ cell_type: 'markdown', metadata: {}, source: src_(`# Chapter ${c.n}. ${c.title}\n\nThe code from [this chapter](${book.site}${c.slug}.html). Run the cells in order.`) },
      ...walk(blocks).filter(b => (isCell(b) && !b.opts.includes('trace') && b.lang === 'py') || b.opts?.includes('cuda') || b.opts?.includes('made')).flatMap((b, i) => {
        const ranks = b.opts.find(o => o.startsWith('ranks:'))?.slice(6);
        if (ranks) { const f = b.opts.find(o => o.startsWith('name:'))?.slice(5) || `program${i}.py`; return [`%%writefile ${f}\n${b.body}`, `!torchrun --nproc_per_node=${ranks} ${f} 2>/dev/null`]; }
        if (b.lang === 'py') return [b.body];
        const f = b.opts.find(o => o.startsWith('name:'))?.slice(5) || `example${i}.${b.opts.includes('cuda') ? 'cu' : 'cpp'}`, x = f.replace(/\.\w+$/, '');
        return [`%%writefile ${f}\n${b.body}`, b.opts.includes('part') ? '' : b.opts.includes('cuda') ? `!nvcc -O2 ${f} -o ${x}${b.opts.filter(o => o.startsWith('lib:')).map(o => ' -l' + o.slice(4)).join('')} && ./${x}` : `!g++ -std=c++20 -O2 ${f} -o ${x} && ./${x}`].filter(Boolean);
      }).map(source => ({ cell_type: 'code', execution_count: null, metadata: {}, outputs: [], source: src_(source) }))];
    write(at('notebooks', c.slug + '.ipynb'), JSON.stringify({ cells, metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, accelerator: 'GPU' }, nbformat: 4, nbformat_minor: 4 }, null, 1));
  }
}

function buildHome() {
  const first = chapters.find(c => c.ready);
  const parts = book.parts.map((p, i) => `<section class="part"><h2>Part ${i + 1}. ${esc(p.title)}</h2><p>${esc(p.about)}</p><ul class="toc">${chapters.filter(c => c.part === i).map(c => (c.ready ? `<li data-slug="${c.slug}" data-n="${c.n}"><span class="n">${c.n}</span><a href="${c.slug}.html">${esc(c.title)}</a></li>` : `<li class="soon"><span class="n">${c.n}</span><span>${esc(c.title)}</span></li>`)).join('')}</ul></section>`).join('\n');
  const home = shell({
    title: book.title, cls: 'home', scripts: ['home'],
    body: `<header class="top"></header>\n<main>\n<h1>${esc(book.title)}</h1>\n${md.render(book.intro)}\n${first ? `<p class="start"><a href="${first.slug}.html">Start with chapter ${first.n}</a></p>` : ''}\n<figure data-fig="home"><div class="stage"></div><figcaption>${esc(book.figure)}</figcaption></figure>\n${parts}\n<p style="margin-top:3rem"><a href="terms.html">Index of terms</a></p>\n</main>`,
  });
  write(at('docs/index.html'), home);
  // GitHub Pages serves the top folder of the repository, so the contents page lives there too.
  write(at('index.html'), home.replace('<head>', '<head><base href="docs/">'));
  write(at('.nojekyll'), '');
  const seen = new Map();
  for (const c of chapters.filter(c => c.ready && fs.existsSync(at('build/terms', c.slug + '.json')))) for (const [t, id] of JSON.parse(read(at('build/terms', c.slug + '.json')))) if (!seen.has(t.toLowerCase())) seen.set(t.toLowerCase(), [t, c, id]);
  const list = [...seen.values()].sort((a, b) => a[0].toLowerCase().localeCompare(b[0].toLowerCase()));
  write(at('docs/terms.html'), shell({
    title: 'Index of terms | ' + book.title,
    body: `<header class="top"><a href="index.html">Contents</a></header>\n<main><h1>Index of terms</h1><p>Each term links to the place where the book first explains it.</p><ul class="terms">${list.map(([t, c, id]) => `<li><a href="${c.slug}.html#${id}">${esc(t)}</a></li>`).join('')}</ul></main>`,
  }));
}

function copyAssets() {
  // book.js starts py-worker.js, and that one fetches support.py, so each is written before the file that asks for it.
  const inner = { 'js/py-worker.js': ['../py/support.py', 'py/support.py'], 'js/book.js': ['py-worker.js', 'js/py-worker.js'] };
  for (const f of ['css/book.css', 'py/support.py', 'js/py-worker.js', 'js/book.js', 'js/theme.js', 'js/highlight.js', 'js/figure.js', 'js/home.js']) {
    let s = read(at('site', f));
    if (inner[f]) { const [name, file] = inner[f]; if (!s.includes(name + '?')) throw new Error(`${f} should ask for ${name}`); s = s.replace(name + '?', name + stamp(file).slice(file.length) + '&'); }
    write(at('docs', f), s);
  }
  fs.cpSync(at('site/data'), at('docs/data'), { recursive: true });
  const font = (pkg, from, to) => { fs.mkdirSync(at('docs/fonts'), { recursive: true }); fs.copyFileSync(at('node_modules/@fontsource-variable', pkg, 'files', from), at('docs/fonts', to)); };
  font('literata', 'literata-latin-wght-normal.woff2', 'literata.woff2'); font('literata', 'literata-latin-wght-italic.woff2', 'literata-italic.woff2');
  font('atkinson-hyperlegible-next', 'atkinson-hyperlegible-next-latin-wght-normal.woff2', 'atkinson-next.woff2'); font('atkinson-hyperlegible-mono', 'atkinson-hyperlegible-mono-latin-wght-normal.woff2', 'atkinson-mono.woff2');
  const kf = at('node_modules/katex/dist/fonts');
  for (const f of fs.readdirSync(kf).filter(f => f.endsWith('.woff2'))) fs.copyFileSync(path.join(kf, f), at('docs/fonts', f));
  write(at('docs/css/katex.css'), read(at('node_modules/katex/dist/katex.min.css')).replace(/url\(fonts\//g, 'url(../fonts/').replace(/,url\([^)]*\.(?:woff|ttf)\) format\("(?:woff|truetype)"\)/g, ''));
  write(at('docs/.nojekyll'), '');
}

const only = process.argv.slice(2);
if (fs.existsSync(at('node_modules'))) copyAssets();
for (const c of chapters.filter(c => c.ready && (!only.length || only.includes(c.slug)))) buildChapter(c);
buildHome();
console.log(`Built ${only.length || chapters.filter(c => c.ready).length} chapter(s).`);
