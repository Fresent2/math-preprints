# Spectral separation for the WZNW spin-three integral

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/wznw-spin-three/) · [PDF](Spectral%20separation%20for%20the%20WZNW%20spin-three%20integral.pdf) · [LaTeX](main.tex)

## Checks

Run in Windows PowerShell with the .NET C# compiler `csc` on the executable path. The Python scripts use exact arithmetic. The sieve is restricted to the charged-word bound in the paper. Compare the three resulting tables with [the archived tables](data/). The charged-jet check uses the separate direct scattering calculation included here.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```powershell
python -m pip install -r verification/requirements.txt
cd verification
python -B -X utf8 frequency_check.py
python -B -X utf8 charged_jet.py
csc /nologo /checked+ /optimize+ /out:FastSieve.exe FastSieve.cs
.\FastSieve.exe 0 42 cores42.tsv
python -B -X utf8 integer_roots.py 42 cores42.tsv jet42.tsv
python -B -X utf8 jet_second.py jet42.tsv jet2_42.tsv
```

Checksums use the archived bytes. Normalize any platform-specific line endings before comparing table entries.

| Table | SHA-256 |
| --- | --- |
| [cores42.tsv](data/cores42.tsv) | `6c1fb89dded246de8e497a5c74baab26a96b02bc0669b595813694db8928bc93` |
| [jet2_42.tsv](data/jet2_42.tsv) | `dd957cd434143f8a76517d924835a27b85c9b04d1327c617cd1f29219733108a` |
| [jet42.tsv](data/jet42.tsv) | `0298b6e705364d78d7c9261434bc42f1ab3784036767c3ec019e7a6440042f69` |

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Related work

The neutral response argument builds on the simple-branch calculation. Separation between different charged words beyond the stated bound remains open.

- [Neutral spectral separation in the WZNW model](https://fresent2.github.io/papers/neutral-wznw/)
- [Kondo eigenvalues from affine Bethe vectors](https://fresent2.github.io/papers/kondo-bethe-vectors/)
- [Exact local–nonlocal commutativity and nonabelian spectral splitting in the quantum SU(2) WZNW model](https://fresent2.github.io/papers/wznw-spectral-splitting/)
