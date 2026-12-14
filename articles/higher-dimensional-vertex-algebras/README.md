# Unitary Reconstruction of Higher-Dimensional Vertex Algebras: Energy Bounds, Locality and Obstructions

Wentao Zeng · [Preprint](https://fresent2.github.io/papers/higher-dimensional-vertex-algebras/) · [PDF](Unitary%20Reconstruction%20of%20Higher-Dimensional%20Vertex%20Algebras%20-%20Energy%20Bounds%2C%20Locality%20and%20Obstructions.pdf) · [LaTeX](main.tex)

## Checks

The Python suite combines exact checks, numerical diagnostics and bounds. For the discrete lemmas in `code/DiscreteChecks.lean`, append `--lean lean` to the command below with Lean 4.24.0 on the executable path. These lemmas cover only part of the argument.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/run_checks.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.
