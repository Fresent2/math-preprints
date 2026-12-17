# Fermionic normal forms and primitive spectral coefficients of the quantum KdV hierarchy

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/fermionic-kdv/) · [PDF](Fermionic%20normal%20forms%20and%20primitive%20spectral%20coefficients%20of%20the%20quantum%20KdV%20hierarchy.pdf) · [LaTeX](main.tex)

## Checks

Run in a disposable copy. The fit regenerates `shifted_polynomials.json`. The two modular logs supply the held-out checks for `independent_check.py`. Use a UTF-8 shell for redirection. This is an earlier approach to the shifted hierarchy.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r requirements.txt
cd code
python -B -X utf8 row_coefficients.py --order 10 --grade 14
python -B -X utf8 row_coefficients.py --order 18 --grade 22 --prime 1000003 > row_modular_1000003.log
python -B -X utf8 row_coefficients.py --order 20 --grade 24 --prime 1000033 > row_modular_1000033.log
python -B -X utf8 fit_fast.py --order 10 --train 8 --check 14
python -B -X utf8 independent_check.py
```

The [archived computational output](results/) uses the .txt extension. Execution times are machine-dependent.

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Related work

Earlier methods paper. The subsequent elliptic trace argument establishes shifted homogeneity and gives stronger bounds for the same hierarchy.

- [The shifted spectrum of quantum KdV](https://fresent2.github.io/papers/shifted-quantum-kdv/)
- [Exact local–nonlocal commutativity and nonabelian spectral splitting in the quantum SU(2) WZNW model](https://fresent2.github.io/papers/wznw-spectral-splitting/)
