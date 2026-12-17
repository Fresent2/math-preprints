# Second extensions at a Yangian resonance

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/second-yangian-extensions/) · [PDF](Second%20extensions%20at%20a%20Yangian%20resonance.pdf) · [LaTeX](main.tex)

## Checks

The first command checks the rational witnesses for both signs. Keep the adjacent [Yangian resonances](../yangian-resonances/) directory, including its certificate. Omit `--quick` for the larger reconstruction. Add `--with-legacy` to replay the earlier calculation as well.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/verify.py --quick
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Papers using this collection

The scripts are shared by this group. The scope of each calculation is specified in the corresponding paper.

- [A cubic relation at Yangian resonances](https://fresent2.github.io/papers/yangian-cubic-relation/)
- [A square grid of Yangian extensions](https://fresent2.github.io/papers/yangian-square-grid/)
- [Finite extensions of Yangian modules](https://fresent2.github.io/papers/finite-yangian-extensions/)
- [Second extensions at a Yangian resonance](https://fresent2.github.io/papers/second-yangian-extensions/)
- [Spectral contraction for Yangian modules](https://fresent2.github.io/papers/yangian-spectral-contraction/)
- [Yangian extensions and the R-matrix](https://fresent2.github.io/papers/yangian-r-matrix/)
