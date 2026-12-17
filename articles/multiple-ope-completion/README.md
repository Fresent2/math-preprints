# Multiple OPEs and obstructions to CFT completion

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/multiple-ope-completion/) · [PDF](Multiple%20OPEs%20and%20obstructions%20to%20CFT%20completion.pdf) · [LaTeX](main.tex)

## Checks

The driver compares six data sets and the generated figure with the files in this directory. Keep `region.tex` next to `main.tex`.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/run_all.py --verify
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.
