# Multiple OPEs and obstructions to CFT completion

Wentao Zeng · [Preprint](https://fresent2.github.io/papers/multiple-ope-completion/) · [PDF](Multiple%20OPEs%20and%20obstructions%20to%20CFT%20completion.pdf) · [LaTeX](main.tex)

## Checks

The driver compares six data sets and the generated figure with the files in this directory. Keep `region.tex` next to `main.tex`.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/run_all.py --verify
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.
