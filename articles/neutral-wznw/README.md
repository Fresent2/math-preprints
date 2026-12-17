# Neutral spectral separation in the WZNW model

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/neutral-wznw/) · [PDF](Neutral%20spectral%20separation%20in%20the%20WZNW%20model.pdf) · [LaTeX](main.tex)

## Checks

The first command compares affine and oscillator determinants through grade seven. The second checks the critical operator products by rational Wick contractions.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r verification/requirements.txt
cd verification
python -B -X utf8 blocktest.py 7
python -B -X utf8 critical_ope.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Related work

This treatment assumes a simple charged branch. The subsequent spin-three paper treats multiple critical eigenvalues and also compares different charged words.

- [Spectral separation for the WZNW spin-three integral](https://fresent2.github.io/papers/wznw-spin-three/)
- [Exact local–nonlocal commutativity and nonabelian spectral splitting in the quantum SU(2) WZNW model](https://fresent2.github.io/papers/wznw-spectral-splitting/)
- [Kondo eigenvalues from affine Bethe vectors](https://fresent2.github.io/papers/kondo-bethe-vectors/)
