fig('shapes', f => {
  // name and shape of the arrays, the expression, the possible answers (the first one is right), and the reason
  const Q = [
    [[['a', '5, 3'], ['b', '3,']], 'a + b', ['(5, 3)', '(3, 5)', 'an error'], 'From the right, 3 meets 3. The missing size of b counts as 1, so b is added to every row of a.'],
    [[['a', '5, 1'], ['b', '5,']], 'a - b', ['(5, 5)', '(5, 1)', '(5,)'], 'From the right, 1 meets 5, and then 5 meets nothing. Both are stretched. This is the most famous mistake of all.'],
    [[['a', '5, 3'], ['b', '5,']], 'a * b', ['an error', '(5, 3)', '(3, 5)'], 'From the right, 3 meets 5, and neither of them is 1. You would need b[:, None], which has the shape (5, 1).'],
    [[['a', '8, 1, 6'], ['b', '7, 1']], 'a + b', ['(8, 7, 6)', '(8, 1, 6)', 'an error'], 'From the right, 6 meets 1, then 1 meets 7, and 8 meets nothing. In each case the larger size wins.'],
    [[['a', '4, 3'], ['b', '3, 2']], 'a @ b', ['(4, 2)', '(4, 3, 2)', '(3, 3)'], 'In a matrix product, the two inner sizes have to be equal, and they disappear.'],
    [[['a', '10, 4, 3'], ['b', '3, 2']], 'a @ b', ['(10, 4, 2)', '(4, 2)', 'an error'], 'The product uses the last two axes. The 10 stands in front as a batch, and b is used for each of them.'],
    [[['q', '2, 5, 8'], ['k', '2, 9, 8']], 'q @ k.swapaxes(1, 2)', ['(2, 5, 9)', '(2, 8, 8)', '(2, 5, 8)'], 'After the swap, k has the shape (2, 8, 9). The two eights meet and disappear. These are the scores of attention with two heads.'],
    [[['x', '8, 3, 5']], 'x.sum(axis=1)', ['(8, 5)', '(8, 3)', '(3, 5)'], 'The axis that you name is the one that disappears. The count begins with 0, so axis 1 is the 3.'],
    [[['x', '8, 3, 5']], 'x.mean(axis=-1, keepdims=True)', ['(8, 3, 1)', '(8, 3)', '(1, 3, 5)'], 'The last axis is reduced to one number, and keepdims leaves a 1 in its place. So you can subtract the result from x.'],
    [[['x', '6, 8']], 'x.reshape(6, 2, 4).transpose(1, 0, 2)', ['(2, 6, 4)', '(6, 4, 2)', '(4, 2, 6)'], 'The 8 is cut into 2 heads with 4 numbers, and then the heads go to the front. This is how attention makes its heads.'],
    [[['x', '5, 4'], ['y', '5,']], 'x[np.arange(5), y]', ['(5,)', '(5, 5)', '(5, 4)'], 'The two lists are read in pairs, so one number is taken from each row. The cross-entropy picks the right classes like this.'],
    [[['x', '6,']], 'x[:, None] - x[None, :]', ['(6, 6)', '(6,)', '(1, 6)'], 'The shapes are (6, 1) and (1, 6). The result has the difference of every pair.'],
  ];
  const s = f.svg(150), row = document.createElement('div'); row.className = 'pick'; f.panel.append(row);
  let i = -1, good = 0, done = 0;
  const next = () => {
    i = (i + 1) % Q.length; const [arrays, what, options, why] = Q[i]; s.clear();
    arrays.forEach(([n, d], k) => { s.text(20, 34 + k * 26, `${n} has the shape`, { size: 14, fill: 'pencil' }); s.text(132, 34 + k * 26, `(${d})`, { size: 16, mono: 1, fill: 'blue' }); });
    s.text(20, 118, what, { size: what.length > 32 ? 14 : 18, mono: 1, bold: 1 });
    const order = options.map((_, k) => k); for (let k = 2; k > 0; k--) { const j = Math.floor(Math.random() * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; }
    row.replaceChildren(...order.map(k => Object.assign(document.createElement('button'), { type: 'button', textContent: options[k], onclick: e => {
      if (row.dataset.over) return; row.dataset.over = 1; done++; if (!k) good++;
      [...row.children].forEach(b => { if (b.textContent === options[0]) { b.style.borderColor = 'var(--green)'; b.style.background = 'var(--green-w)'; } else if (b === e.currentTarget) { b.style.borderColor = 'var(--red)'; b.style.background = 'var(--red-w)'; } });
      f.note(`${k ? `The result is ${options[0]}.` : 'Yes.'} ${why} You have ${good} of ${done} right.`); go.disabled = false;
    } })));
    delete row.dataset.over; go.disabled = true; f.note(`Question ${i + 1} of ${Q.length}.`);
  };
  const go = f.button('Next one', next); next();
});
