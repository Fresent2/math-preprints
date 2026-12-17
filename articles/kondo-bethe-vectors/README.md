# Kondo eigenvalues from affine Bethe vectors

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/kondo-bethe-vectors/) · [PDF](Kondo%20eigenvalues%20from%20affine%20Bethe%20vectors.pdf) · [LaTeX](main.tex)

## Checks

The third command writes the finite vacuum calculation for grades 2 through 30. Compare the result with [the archived table](data/vacuum30.tsv). The remaining scripts test the commutation and Ward identities.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r verification/requirements.txt
cd verification
python -B -X utf8 kondo_check.py
python -B -X utf8 ward_check.py
python -B -X utf8 vacuum_check.py 2 30 vacuum30.tsv
```

Checksums use the archived bytes. Normalize any platform-specific line endings before comparing table entries.

| Table | SHA-256 |
| --- | --- |
| [vacuum30.tsv](data/vacuum30.tsv) | `b09291ad38adc715a5aea01f61c7fde83611e78cafef0775ae96f77b9bd195e6` |

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Related work

The large-weight study gives a second derivation of the one-site commutation identity. Here the action on Bethe vectors is proved for any number of sites.

- [Spectral separation for the WZNW spin-three integral](https://fresent2.github.io/papers/wznw-spin-three/)
- [Exact local–nonlocal commutativity and nonabelian spectral splitting in the quantum SU(2) WZNW model](https://fresent2.github.io/papers/wznw-spectral-splitting/)
