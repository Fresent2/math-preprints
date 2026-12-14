# Neutral spectral separation in the WZNW model

Wentao Zeng · [Preprint](https://fresent2.github.io/papers/neutral-wznw/) · [PDF](Neutral%20spectral%20separation%20in%20the%20WZNW%20model.pdf) · [LaTeX](main.tex)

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
