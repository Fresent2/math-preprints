# Energy Bounds and Unitary Vertex Reconstruction

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/unitary-vertex-reconstruction/) · [PDF](Energy%20Bounds%20and%20Unitary%20Vertex%20Reconstruction.pdf) · [LaTeX](main.tex)

## Checks

This suite includes exact calculations and numerical tests. Append `--lean lean` to check the lemmas in `code/Discrete.lean` with Lean 4.24.0 on the executable path. The formalized statements have a narrower scope than the paper.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/run_checks.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Papers using this collection

The scripts are shared by this group. The scope of each calculation is specified in the corresponding paper.

- [Energy Bounds and Unitary Vertex Reconstruction](https://fresent2.github.io/papers/unitary-vertex-reconstruction/)
- [Energy Bounds from Real OPE Powers](https://fresent2.github.io/papers/real-ope-powers/)
- [Finite Tests for Vertex Algebra Reconstruction](https://fresent2.github.io/papers/finite-vertex-tests/)
- [Indeterminate Moments of Conformal Fields](https://fresent2.github.io/papers/indeterminate-field-moments/)
- [Mixed Moments of Local Observables](https://fresent2.github.io/papers/mixed-observable-moments/)
- [Twist Gaps at Individual Spins](https://fresent2.github.io/papers/individual-spin-gaps/)
- [Twist Moments at Large Spin](https://fresent2.github.io/papers/large-spin-moments/)
- [Zeros and Domains of Wick Squares](https://fresent2.github.io/papers/wick-square-domains/)
