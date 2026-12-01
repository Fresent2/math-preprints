"""Independent finite-section test for L=-d_r^2+2cos(r) on a 2pi circle.

No external packages.  This is a numerical consistency test of the
infinite-volume Fourier-path proof, together with an exact small matrix test.
"""
from fractions import Fraction
from math import comb, fsum, pi


def selected_inverse(kappa, cutoff, exact=False):
    one = Fraction(1) if exact else 1.0
    # LDL^t pivots; neighboring Fourier modes have coupling 1.
    inverse_pivot = []
    for n in range(-cutoff, cutoff + 1):
        previous = inverse_pivot[-1] if inverse_pivot else 0
        inverse_pivot.append(one / (n*n + kappa*kappa - previous))
    diagonal = inverse_pivot.copy()
    for i in range(len(diagonal) - 2, -1, -1):
        diagonal[i] += inverse_pivot[i]**2 * diagonal[i+1]
    return inverse_pivot, diagonal


def inverse_entry(inverse_pivot, diagonal, i, j):
    if i > j:
        i, j = j, i
    entry = diagonal[j]
    for m in range(i, j):
        entry *= -inverse_pivot[m]
    return entry


def check_exact():
    kappa, cutoff = 4, 3
    inverses, diagonal = selected_inverse(kappa, cutoff, True)
    size = 2*cutoff + 1
    for i in range(size):
        for j in range(size):
            product = ((i-cutoff)**2 + kappa**2) * inverse_entry(inverses, diagonal, i, j)
            if i > 0:
                product += inverse_entry(inverses, diagonal, i-1, j)
            if i < size-1:
                product += inverse_entry(inverses, diagonal, i+1, j)
            assert product == int(i == j)


def main():
    check_exact()
    print('7x7 rational inverse identity: PASS')
    print('kappa    cutoff    normalized Fourier coefficients j=1,2,3,4 (limit 1)')
    previous = [1.0] * 4
    for kappa in (4, 8, 16, 32, 64, 128):
        cutoff = 96*kappa
        inverses, diagonal = selected_inverse(kappa, cutoff)
        values = []
        for j in range(1, 5):
            fourier = fsum(inverse_entry(inverses, diagonal, i, i+j)
                            for i in range(len(diagonal)-j)) / (2*pi)
            expected = (-1)**j * comb(2*j,j)/(2*4**j) * kappa**(-2*j-1)
            ratio = fourier/expected
            assert abs(ratio-1) < previous[j-1]
            previous[j-1] = abs(ratio-1)
            values.append(f'{ratio:.9f}')
        print(f'{kappa:5d}   {cutoff:6d}    ' + '   '.join(values))
    assert max(previous) < 0.001


if __name__ == '__main__':
    main()
