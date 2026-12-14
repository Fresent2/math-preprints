# Forests in mixed reflection equations

Wentao Zeng · [Preprint](https://fresent2.github.io/papers/mixed-reflection-forests/) · [PDF](Forests%20in%20mixed%20reflection%20equations.pdf) · [LaTeX](main.tex)

## Checks

The quick run checks stored pencils, colour solutions and small controls. For independent reconstructions and larger models, use `--core` or omit `--quick`. The optional bottom-model audit is described in `code/structure_checks.py`.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/verify.py --quick
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Papers using this collection

The scripts are shared by this group. The scope of each calculation is specified in the corresponding paper.

- [Forests in mixed reflection equations](https://fresent2.github.io/papers/mixed-reflection-forests/)
- [Ranks of mixed reflection partners](https://fresent2.github.io/papers/mixed-partner-ranks/)
- [Spectral jumps for columns and rectangles](https://fresent2.github.io/papers/column-rectangle-jumps/)
