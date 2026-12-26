/* A very small syntax highlighter. The build script and the browser share it. */
(() => {
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const words = s => new RegExp(`\\b(?:${s.trim().split(/\s+/).join('|')})\\b`, 'y');
  const num = [/\b(?:0x[\da-fA-F]+|\d[\d_]*\.?\d*(?:e[+-]?\d+)?f?)\b/y, 'd'];
  const str = [/"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/y, 's'];
  const hash = [/#.*/y, 'c'];
  const rules = {
    py: [hash, [/[rfbRFB]{0,2}("""[\s\S]*?"""|'''[\s\S]*?''')/y, 's'], [/[rfbRFB]{0,2}(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')/y, 's'],
      [/@[\w.]+/y, 'd'],
      [words('and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield match case'), 'k'],
      [/\b[A-Za-z_]\w*(?=\()/y, 'f'], num],
    cpp: [[/\/\/.*|\/\*[\s\S]*?\*\//y, 'c'], [/#\w+.*/y, 'd'], str,
      [words('__global__ __device__ __host__ __shared__ __constant__ __restrict__ alignas auto bool break case char class const constexpr continue default delete do double else enum extern false float for if inline int int64_t long namespace new nullptr operator private public return short signed size_t sizeof static struct switch template this true typedef typename uint8_t uint32_t unsigned using virtual void volatile while'), 'k'],
      [/\b[A-Za-z_]\w*(?=\()/y, 'f'], num],
    sql: [[/--.*/y, 'c'], [/'(?:''|[^'])*'/y, 's'],
      [new RegExp(words('select from where group by order having join left right inner outer full on as and or not null is in between like limit offset insert into values create table index primary key foreign references update set delete distinct case when then else end union all with over partition rows desc asc integer text real date begin commit rollback explain query plan exists unique default').source, 'iy'), 'k'],
      [/\b\w+(?=\()/y, 'f'], num],
    sh: [hash, str, [/\$\w+|\$\{[^}]+\}/y, 'd'], [/^\$ /my, 'c']],
    yaml: [hash, str, [/^[ \t-]*[\w./-]+(?=:)/my, 'k'], num],
    json: [[/"(?:\\.|[^"\\])*"(?=\s*:)/y, 'k'], str, [words('true false null'), 'd'], num],
    docker: [hash, str, [/^(?:FROM|RUN|COPY|WORKDIR|ENV|EXPOSE|CMD|ENTRYPOINT|ARG|USER|HEALTHCHECK)\b/my, 'k']],
    hcl: [hash, str, [words('resource variable output provider terraform module data locals true false'), 'k'], num],
    js: [[/\/\/.*/y, 'c'], str, [words('const let function return if else for of new async await'), 'k'], num],
  };
  const alias = { python: 'py', bash: 'sh', c: 'cpp', cuda: 'cpp', yml: 'yaml', dockerfile: 'docker', toml: 'yaml', terraform: 'hcl' };
  globalThis.highlight = (code, lang) => {
    const set = rules[alias[lang] || lang];
    if (!set) return esc(code);
    let out = '', plain = '', i = 0;
    const flush = () => { out += esc(plain); plain = ''; };
    next: while (i < code.length) {
      const prev = code[i - 1];
      for (const [re, cls] of set) {
        re.lastIndex = i;
        const m = re.exec(code);
        if (m && m[0] && !(cls !== 'c' && cls !== 's' && prev && /\w/.test(prev))) {
          flush();
          out += m[0].split('\n').map(p => p && `<span class="${cls}">${esc(p)}</span>`).join('\n');
          i += m[0].length;
          continue next;
        }
      }
      plain += code[i++];
    }
    flush();
    return out;
  };
})();
