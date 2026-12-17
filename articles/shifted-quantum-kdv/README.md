# The shifted spectrum of quantum KdV

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/shifted-quantum-kdv/) · [PDF](The%20shifted%20spectrum%20of%20quantum%20KdV.pdf) · [LaTeX](main.tex)

## Checks

The first two commands compute the two inverse-series sequences through order one million, with a second implementation for the first prime. The remaining commands test rational formulas, quadratic coefficients and finite matrix calculations. The arithmetic nonvanishing problem for arbitrary order remains open.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r verification/requirements.txt
cd verification
python -B -X utf8 diagonal.py --order 1000000 --prime 998244353 1000000007
python -B -X utf8 diagonal.py --order 1000000 --prime 998244353 --variant
python -B -X utf8 kdv_series.py --order 22 --top 6 --out local.json
python -B -X utf8 quadratic.py local.json
python -B -X utf8 operator_test.py --file local.json --grade 15 --top 4 --order 16 --prime 1000003
python -B -X utf8 operator_test.py --file local.json --grade 16 --top 6 --order 22 --prime 1000033
```

SHA-256 of the ASCII rows printed by the diagonal calculation, using `g_0 = -1`.

| Prime | SHA-256 |
| --- | --- |
| 998244353 | `5ae5190ada946fdace0c7c9b1ee918bb060588ec81208e33de7a6b711172d3b5` |
| 1000000007 | `bddd6ac2f8a731bb2d4c4e2dc8c86b1b282db4c2e993ed1c597e9aae3df7b657` |

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Related work

The companion on fermionic normal forms gives an independent bounded-rank reduction. The general arithmetic nonvanishing question is open.

- [Fermionic normal forms and primitive spectral coefficients of the quantum KdV hierarchy](https://fresent2.github.io/papers/fermionic-kdv/)
- [Spectral separation for the WZNW spin-three integral](https://fresent2.github.io/papers/wznw-spin-three/)
