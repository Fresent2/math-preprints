# Unitary Reconstruction of Higher-Dimensional Vertex Algebras: Energy Bounds, Locality and Obstructions

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/higher-dimensional-vertex-algebras/) · [PDF](Unitary%20Reconstruction%20of%20Higher-Dimensional%20Vertex%20Algebras%20-%20Energy%20Bounds%2C%20Locality%20and%20Obstructions.pdf) · [LaTeX](main.tex)

## Checks

The Python suite combines exact checks, numerical diagnostics and bounds. For the discrete lemmas in `code/DiscreteChecks.lean`, append `--lean lean` to the command below with Lean 4.24.0 on the executable path. These lemmas cover only part of the argument.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/run_checks.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.
