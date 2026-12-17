# Local structure of unitary Yang–Baxter operators

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/unitary-yang-baxter/) · [PDF](Local%20structure%20of%20unitary%20Yang%E2%80%93Baxter%20operators.pdf) · [LaTeX](main.tex)

## Checks

The four commands run unit tests, audit the finite database, verify the algebra and replay the core computations. The comparison extends to twelve crossings. See the [database notes](knot_database/) for normalization, provenance and the bundled KnotInfo license. `tools/reproduce.py --help` also lists the larger and native comparison modes.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r requirements.txt
python -B -X utf8 -m unittest discover -s tests -v
python -B -X utf8 tools/reproduce.py audit
python -B -X utf8 tools/reproduce.py algebra
python -B -X utf8 tools/reproduce.py core
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Papers using this collection

The scripts are shared by this group. The scope of each calculation is specified in the corresponding paper.

- [Counterexamples to the Galindo–Rowell conjecture](https://fresent2.github.io/papers/galindo-rowell-counterexamples/)
- [Local structure of unitary Yang–Baxter operators](https://fresent2.github.io/papers/unitary-yang-baxter/)
