# Determinantal jets and reflection equations

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/determinantal-jets/) · [PDF](Determinantal%20jets%20and%20reflection%20equations.pdf) · [LaTeX](main.tex)

## Checks

The first command compares a short run with the digests in `audit/checks.json`. The second computes the leading terms. Replace `--quick` with `--full` for the larger parameter ranges.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/verify.py --quick
python -B -X utf8 code/leading.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Papers using this collection

The scripts are shared by this group. The scope of each calculation is specified in the corresponding paper.

- [Collision ideals and powers of linear forms](https://fresent2.github.io/papers/collision-ideals/)
- [Collision orders in twisted matrix products](https://fresent2.github.io/papers/twisted-collision-orders/)
- [Determinantal jets and reflection equations](https://fresent2.github.io/papers/determinantal-jets/)
- [Determinants and twisted matrix products](https://fresent2.github.io/papers/twisted-determinants/)
- [Exterior powers and nilpotent trace currents](https://fresent2.github.io/papers/nilpotent-trace-currents/)
- [Exterior powers in the twisted matrix equation](https://fresent2.github.io/papers/twisted-exterior-powers/)
- [Nilpotent traces in singular reflection algebras](https://fresent2.github.io/papers/singular-nilpotent-traces/)
- [Reflection equations and classical freeness](https://fresent2.github.io/papers/classical-freeness/)
- [Star slices and annihilator ideals](https://fresent2.github.io/papers/star-annihilators/)
- [Trace and determinant series in reflection equations](https://fresent2.github.io/papers/trace-determinant-series/)
- [Trace currents on the square-zero matrix scheme](https://fresent2.github.io/papers/square-zero-traces/)
- [Trace insertions and the PBW filtration](https://fresent2.github.io/papers/trace-pbw-filtration/)
- [Two-dimensional blocks in reflection equations](https://fresent2.github.io/papers/two-dimensional-blocks/)
