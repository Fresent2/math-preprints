# Singular transitions at reflecting Wilson lines

Wentao Zeng · [Preprint](https://fresent2.github.io/papers/singular-wilson-transitions/) · [PDF](Singular%20transitions%20at%20reflecting%20Wilson%20lines.pdf) · [LaTeX](main.tex)

## Checks

The driver recomputes the certificate and checks the stored data with an independent calculation. For a shorter check of the stored output, append `--quick`. Leave Python assertions enabled.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/verify.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.
