# Spectral limits of finite conformal bootstrap tests

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/bootstrap-spectral-limits/) · [PDF](Spectral%20limits%20of%20finite%20conformal%20bootstrap%20tests.pdf) · [LaTeX](main.tex)

## Checks

The first command checks the sharp bounds. The second replays the thirteen cases against `certificates/`. For a shorter run, append `--quick` to the second command. The interval calculations may have different printed endpoints across platforms.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r requirements.txt
python -B -X utf8 -OO validation/check_sharp.py
python -B -X utf8 -OO code/run_all.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Papers using this collection

The scripts are shared by this group. The scope of each calculation is specified in the corresponding paper.

- [Common realizations of mixed scalar crossing data](https://fresent2.github.io/papers/mixed-scalar-realizations/)
- [Finite-order obstructions to conformal positivity](https://fresent2.github.io/papers/finite-positivity-obstructions/)
- [Finite crossing and twist gaps in four dimensions](https://fresent2.github.io/papers/four-dimensional-twist-gaps/)
- [Local realizability of dimension-two scalar data](https://fresent2.github.io/papers/dimension-two-realizability/)
- [Mixed scalar crossing and spin-two exchange](https://fresent2.github.io/papers/spin-two-exchange/)
- [Obstructions to higher-point OPE extensions](https://fresent2.github.io/papers/higher-point-obstructions/)
- [Positive block expansions in three dimensions](https://fresent2.github.io/papers/three-dimensional-blocks/)
- [Spectral limits of finite conformal bootstrap tests](https://fresent2.github.io/papers/bootstrap-spectral-limits/)
- [Spin-two current algebras in three dimensions](https://fresent2.github.io/papers/spin-two-currents/)
- [The cost of finite crossing on even twists](https://fresent2.github.io/papers/even-twist-crossing-cost/)
- [Twist edges and rigidity at fixed spin](https://fresent2.github.io/papers/fixed-spin-twist-edges/)
