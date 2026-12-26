/* Runs the reader's Python away from the page, so that an endless loop can be stopped. */
const BASE = new URL(import.meta.url).searchParams.get('from') || 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
let py;
const ready = (async () => {
  const { loadPyodide } = await import(BASE + 'pyodide.mjs');
  py = await loadPyodide({ indexURL: BASE });
  const dec = new TextDecoder();
  py.setStdout({ write: b => { postMessage({ out: dec.decode(b, { stream: true }) }); return b.length; } });
  py.setStderr({ write: b => b.length });
  py.FS.writeFile('support.py', await (await fetch(new URL('../py/support.py', import.meta.url))).text());
  py.runPython('import sys; sys.path.insert(0, ""); import support');
})();
onmessage = async ({ data }) => {
  try {
    await ready;
    // Pyodide would print its own messages about packages into the reader's output
    const messageCallback = m => { if (m.startsWith('Loading')) postMessage({ state: 'loading' }); };
    if (data.kind !== 'sql') await py.loadPackagesFromImports(data.code, { messageCallback, errorCallback: () => {} });
    postMessage({ state: 'running' });
    postMessage({ done: true, ok: py.globals.get('support').run(data.kind, data.code) });
  } catch (e) { postMessage({ done: true, ok: false, fail: String(e) }); }
};
