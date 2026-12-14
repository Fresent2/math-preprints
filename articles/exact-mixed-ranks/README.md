# Exact ranks in mixed reflection equations

Wentao Zeng · [Preprint](https://fresent2.github.io/papers/exact-mixed-ranks/) · [PDF](Exact%20ranks%20in%20mixed%20reflection%20equations.pdf) · [LaTeX](main.tex)

## Checks

The core run checks the rank calculations, strings, rectangles, cycles and hook intervals. Omit `--core` for the additional exterior and auxiliary tests. Keep `--save` off when comparing the archived JSON files.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. The Python checks use the standard library. Run the commands in order.

```sh
python -B -X utf8 code/verify.py --core
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Papers using this collection

The scripts are shared by this group. The scope of each calculation is specified in the corresponding paper.

- [Exact ranks in mixed reflection equations](https://fresent2.github.io/papers/exact-mixed-ranks/)
- [Rank gaps for a hook representation](https://fresent2.github.io/papers/hook-rank-gaps/)
