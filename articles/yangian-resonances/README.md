# Extensions at Yangian resonances

> This article was generated with the help of AI. I do not claim credit for it, and I have no interest in being cited or acknowledged as its author. If you are researching this topic or would like to build on this work, please feel free to take it and use it freely: you may quote it, adapt it, extend it, or republish it however you wish, with no attribution required. I am offering it here in the hope that it may be of some use to anyone working in this direction.

[Preprint](https://fresent2.github.io/papers/yangian-resonances/) · [PDF](Extensions%20at%20Yangian%20resonances.pdf) · [LaTeX](main.tex)

## Checks

The driver recomputes the certificate and checks the stored data with an independent calculation. For a shorter check of the stored output, append `--quick`. Leave Python assertions enabled.

Start in a working copy of this article directory with Python 3.14.4 and a clean virtual environment. Install the listed dependencies first. Run the commands in order.

```sh
python -m pip install -r code/requirements.txt
python -B -X utf8 code/verify.py
```

The calculations check the stated examples, cutoffs or certificates. The analytical proofs and assumptions are given in the papers.

## Related work

The product image computed here is 18-dimensional. The second-extension paper computes the full 20-dimensional group for these endpoints.

- [Second extensions at a Yangian resonance](https://fresent2.github.io/papers/second-yangian-extensions/)
- [A cubic relation at Yangian resonances](https://fresent2.github.io/papers/yangian-cubic-relation/)
- [Finite extensions of Yangian modules](https://fresent2.github.io/papers/finite-yangian-extensions/)
