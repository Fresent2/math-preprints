# Exact local–nonlocal commutativity and nonabelian spectral splitting in the quantum SU(2) WZNW model

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/wznw-spectral-splitting/) · [PDF](Exact%20local%E2%80%93nonlocal%20commutativity%20and%20nonabelian%20spectral%20splitting%20in%20the%20quantum%20SU%282%29%20WZNW%20model.pdf) · [LaTeX](main.tex)

## Checks

These commands compare the KdV reduction, fifth moments, Ward identities and the quartic scattering calculation. Compare `replay.json` with `quartic_edge.json` as parsed JSON. The subsequent spin-three study gives the larger range using a different expansion.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
cd code
python -B -X utf8 kdv_comparison.py
python -B -X utf8 fifth_moments.py cross 10
python -B -X utf8 fifth_ward_check.py 8
python -B -X utf8 fifth_moments.py 42 0
python -B -X utf8 ward_symbolic_kernels.py
python -B -X utf8 quartic_certificate.py cross 9
python -B -X utf8 quartic_edge.py 24 --json replay.json
```

The [archived computational output](results/) uses the .txt extension. Execution times are machine-dependent.

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Related work

Earlier methods paper. The later spin-three paper uses a critical-level expansion and improves the separation range. The large-weight calculation and scattering formulas here are complementary.

- [Spectral separation for the WZNW spin-three integral](https://fresent2.github.io/papers/wznw-spin-three/)
- [Neutral spectral separation in the WZNW model](https://fresent2.github.io/papers/neutral-wznw/)
- [Kondo eigenvalues from affine Bethe vectors](https://fresent2.github.io/papers/kondo-bethe-vectors/)
