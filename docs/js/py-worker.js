/* Runs the reader's Python away from the page, so that an endless loop can be stopped. */
const BASE = new URL(import.meta.url).searchParams.get('from') || 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
let py, text = '', times = 0, last = 0;

// The first 300 pieces of output are sent at once. After that they are collected,
// because a loop that never ends would bury the page under its messages.
const send = () => { if (text) postMessage({ out: text.slice(-40000) }); text = ''; last = performance.now(); };

const ready = (async () => {
  const { loadPyodide } = await import(BASE + 'pyodide.mjs');
  py = await loadPyodide({ indexURL: BASE });
  const dec = new TextDecoder();
  py.setStdout({ write: b => {
    text += dec.decode(b, { stream: true });
    if (++times < 300 || performance.now() - last > 100) send();
    return b.length;
  } });
  py.setStderr({ write: b => b.length });
  py.FS.writeFile('support.py', await (await fetch(new URL('../py/support.py?v=7d3dcaa3&', import.meta.url))).text());
  py.runPython('import sys; sys.path.insert(0, ""); import support');
})();

onmessage = async ({ data }) => {
  let quit = 'Python could not be fetched. Check your connection and press Run again.';
  try {
    await ready;
    if (data.kind !== 'sql') {
      // Without these two, Pyodide prints its own messages into the reader's output.
      quit = 'A library could not be fetched. Check your connection and press Run again.';
      let bad = '';
      const messageCallback = m => { if (m.startsWith('Loading')) postMessage({ say: 'Fetching a library. The first time takes a few seconds.' }); };
      await py.loadPackagesFromImports(data.code + '\n' + data.tests, { messageCallback, errorCallback: m => { bad += m; } });
      if (bad) throw bad;
    }
    quit = 'Python broke down while it ran this code. Press Run to start it again.';
    postMessage({ say: 'Running' });
    times = 0;
    const ok = py.globals.get('support').run(data.kind, data.code, data.tests);
    send();
    postMessage({ done: true, ok });
  } catch (e) { console.error(e); postMessage({ quit }); }
};
