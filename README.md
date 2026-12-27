# AI and machine learning engineering, starting from zero

An interactive textbook that begins with what a computer does when it runs a program and ends with training and serving large language models on many GPUs. The last part prepares you for interviews. The book assumes no programming and no maths.

Read it here: https://chingkheinganba231005.github.io/AIMLLLM-engineer-/

The book has nine parts, and they are meant to be read in order:

1. Programming
2. Maths
3. Classical machine learning and data
4. Deep learning
5. Large language models
6. Production and MLOps
7. GPUs and performance
8. Large-scale training and serving
9. Interviews

The pages have a light and a dark theme. They follow the setting of your device, and a button at the top of each page switches between the two.

Python and SQL examples run inside the page. Examples that need PyTorch or a GPU are collected in `notebooks/`, and each chapter links to its own notebook in Google Colab. The numbers, titles and levels of the LeetCode questions in part 9 are kept in `build/leetcode.json`.

## How the book is built

The text of each chapter is a Markdown file in `chapters/`, and the figures for that chapter are in the JavaScript file with the same name. `build/build.mjs` turns them into the website in `docs/`. It also runs the code in the chapters and stores what the code really prints, so the output you see on a page was not typed in by hand.

```
npm install
node build/build.mjs                  # the whole book
node build/build.mjs first-python     # one chapter
cd docs && python3 -m http.server     # then open http://localhost:8000
```

Python 3 with NumPy, pandas and scikit-learn is needed to run changed examples. If you use the versions that also run inside the pages (Python 3.14, NumPy 2.4.6, SciPy 1.18.0, pandas 3.0.2 and scikit-learn 1.8.0), readers will get the same numbers that are printed in the book. The deep learning chapters also need PyTorch, and the C++ examples need `g++`. The folder `models/` holds the weights of the small GPT that is trained in the book and used again in later chapters.
