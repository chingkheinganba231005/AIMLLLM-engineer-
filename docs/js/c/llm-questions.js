fig('napkin', f => {
  // the question, the possible answers (the first one is right), and how to get there
  const Q = [
    ['A model has 70 billion weights with 16 bits each. How much memory do they need?', ['140 GB', '70 GB', '1,120 GB'], '16 bits are 2 bytes, and twice 70 billion is 140 billion bytes. An H100 has 80 GB, so one card isn\'t enough.'],
    ['The same model is stored with 4 bits for each weight. How much memory now?', ['35 GB', '70 GB', '280 GB'], 'Half a byte for each weight. Now it fits on one card, and there is room for the conversations.'],
    ['You train all 7 billion weights of a model with Adam. How much memory do you need, without the activations?', ['112 GB', '14 GB', '28 GB'], 'About 16 bytes for each weight. 4 are for the weight, 4 for the gradient, and 8 for the two averages.'],
    ['How many weights does one block with the width 4,096 have?', ['200 million', '17 million', '2 billion'], '12 times the square of 4,096 is 201 million. The attention has 4 of the 12 parts, and the MLP has 8.'],
    ['How many tokens are 1,500 English words?', ['2,000', '1,100', '6,000'], 'One token is about three quarters of a word, so you divide 1,500 by 0.75.'],
    ['The KV cache takes 128 KB for each token. How much does a conversation with 8,000 tokens need?', ['1 GB', '128 MB', '16 GB'], '8,000 times 128 KB is about a million KB. With fifty such conversations, the cache is larger than most models.'],
    ['How many tokens should a model with 10 billion weights read, by the rule of Chinchilla?', ['200 billion', '10 billion', '20,000 billion'], '20 for each weight. Most models of today read more, because it pays off when many people use them.'],
    ['How many calculations does this training take, with 10 billion weights and 200 billion tokens?', ['1.2 · 10\u00b2\u00b2', '2 · 10\u00b2\u00b9', '1.2 · 10\u00b9\u2076'], '6 times the weights times the tokens. For each weight and token, the way forwards needs 2 calculations and the way back needs 4.'],
    ['The weights take 16 GB, and the card can read 3.35 TB per second. How fast can one answer be at most?', ['210 tokens per second', '21 tokens per second', '3,350 tokens per second'], 'For each token, all the weights have to be read once, and 3,350 divided by 16 is about 210.'],
    ['An agent needs 10 steps, and each one works in 90% of the cases. How often does everything work?', ['35%', '65%', '90%'], '0.9 to the power of 10 is 0.35. Mistakes add up quickly.'],
    ['You train LoRA with the rank 8 for a matrix of 4,096 × 4,096. How many weights are trained?', ['65,536', '32,768', '2 million'], 'There are two thin matrices, each with 8 times 4,096 weights. The large one has 17 million, so this is 0.4% of it.'],
    ['A thousand questions have 2,000 tokens each, and each answer has 500. A million tokens cost 1 dollar to read and 4 dollars to write. What do you pay?', ['4 dollars', '2.50 dollars', '40 dollars'], 'You read 2 million tokens for 2 dollars and write half a million for another 2.'],
  ];
  const box = document.createElement('p'); box.className = 'ask big'; box.style.minHeight = '7.4em'; f.stage.append(box);
  f.test(Q.map(([q, a, why]) => ({ q, a, why })), x => { box.textContent = x.q; });
});
