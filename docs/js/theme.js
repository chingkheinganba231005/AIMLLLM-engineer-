/* Light or dark. The book follows the device until the reader presses the button at the top, and the
   choice stays in this browser. This file runs before the page is drawn, so nothing flashes in the wrong colours. */
(() => {
  const root = document.documentElement, night = matchMedia('(prefers-color-scheme: dark)');
  const button = Object.assign(document.createElement('button'), { type: 'button', className: 'theme' });
  const device = () => (night.matches ? 'dark' : 'light');
  let choice = null;
  const recall = () => { try { choice = localStorage.getItem('theme'); } catch {} };
  const show = () => {
    const t = choice || device();
    root.dataset.theme = t;
    document.querySelector('meta[name="theme-color"]').content = t === 'dark' ? '#1e2b29' : '#ffffff';
    button.textContent = t === 'dark' ? 'Light theme' : 'Dark theme';
    dispatchEvent(new Event('theme'));
  };
  button.addEventListener('click', () => {
    const t = root.dataset.theme === 'dark' ? 'light' : 'dark';
    choice = t === device() ? null : t; // if both agree again, go on following the device
    try { choice ? localStorage.setItem('theme', choice) : localStorage.removeItem('theme'); } catch {}
    show();
  });
  recall(); show();
  night.addEventListener('change', show);
  addEventListener('storage', e => { if (e.key === 'theme' || e.key === null) { recall(); show(); } });
  addEventListener('pageshow', e => { if (e.persisted) { recall(); show(); } });
  document.addEventListener('DOMContentLoaded', () => document.querySelector('.top').append(button));
})();
