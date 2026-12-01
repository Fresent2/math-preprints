"""Generate the numerical data for the paper's two-panel plot using Python's stdlib."""
from math import cos, sin, pi, sqrt, cosh
from pathlib import Path


def trace(energy, steps):
    dr = 2*pi/steps
    v = (1., 0., 0., 1.)
    def rhs(r, y):
        q = -0.5*cos(r) + 0.25*sin(r)**2
        a,b,c,d = y
        return c,d,(q-energy)*a,(q-energy)*b
    def add(y, k, h):
        return tuple(a+h*b for a,b in zip(y,k))
    for i in range(steps):
        r = i*dr
        k1 = rhs(r,v)
        k2 = rhs(r+dr/2,add(v,k1,dr/2))
        k3 = rhs(r+dr/2,add(v,k2,dr/2))
        k4 = rhs(r+dr,add(v,k3,dr))
        v = tuple(x+dr*(a+2*b+2*c+d)/6 for x,a,b,c,d in zip(v,k1,k2,k3,k4))
    return v[0]+v[3]


def main():
    target = Path(__file__).resolve().parents[1] / "figure_data.dat"
    lines = ["r q energy left right"]
    for j in range(41):
        r = pi*j/20
        energy = (j-20)/500.
        left = trace(energy, 512)
        assert abs(left-trace(energy, 1024)) < 1.e-7
        right = 2*(cos(2*pi*sqrt(energy)) if energy >= 0 else cosh(2*pi*sqrt(-energy)))
        lines.append(f"{r:.9f} {-0.5*cos(r)+0.25*sin(r)**2:.9f} {energy:.6f} {left:.9f} {right:.9f}")
    target.write_text("\n".join(lines)+"\n", encoding="ascii")
    print("41 energies; two independent step sizes agree to 1e-7.")


if __name__ == "__main__":
    main()

