"""Independent checks for the rank-two holonomy matching calculation. Python 3.9+ stdlib."""
import json
from fractions import Fraction
from math import cos, pi, sqrt


def ground_shift(amplitude, frequency, cutoff):
    """Bisection of the lowest eigenvalue in the normalized even Fourier basis."""
    diagonal = [(frequency * k) ** 2 for k in range(cutoff + 1)]
    off_diagonal = [amplitude / sqrt(2)] + [amplitude / 2] * (cutoff - 1)
    lo, hi = -abs(amplitude) - 1.0, 0.0
    for _ in range(75):
        x = (lo + hi) / 2
        pivot = diagonal[0] - x
        for k, link in enumerate(off_diagonal, start=1):
            if pivot <= 0:
                break
            pivot = diagonal[k] - x - link ** 2 / pivot
        if pivot > 0:
            lo = x
        else:
            hi = x
    return -(lo + hi) / 2


def fundamental_matrix(mean, amplitude, frequency, steps=4096):
    """Classical RK4 for y''=(mean + amplitude*cos(frequency*r)) y, fundamental columns."""
    step = 2 * pi / steps
    def rhs(r, y):
        q = mean + amplitude * cos(frequency * r)
        a, b, c, d = y
        return (c, d, q * a, q * b)
    def shift(y, v, scale):
        return tuple(a + scale * b for a, b in zip(y, v))
    y = (1., 0., 0., 1.)
    for k in range(steps):
        r = k * step
        k1 = rhs(r, y)
        k2 = rhs(r + step/2, shift(y, k1, step/2))
        k3 = rhs(r + step/2, shift(y, k2, step/2))
        k4 = rhs(r + step, shift(y, k3, step))
        y = tuple(x + step * (a + 2*b + 2*c + d) / 6
                  for x, a, b, c, d in zip(y, k1, k2, k3, k4))
    return y


def series(frequency, through=4):
    """Purely rational Fourier perturbation theory with c_0=1 and c_{-k}=c_k."""
    coefficients = {(0, 0): Fraction(1)}
    energies = {}
    for degree in range(1, through + 1):
        energies[degree] = coefficients.get((1, degree - 1), Fraction(0))
        for k in range(1, degree + 1):
            feedback = sum(energies[j] * coefficients.get((k, degree - j), 0)
                           for j in range(1, degree + 1))
            forcing = (coefficients.get((k - 1, degree - 1), 0)
                       + coefficients.get((k + 1, degree - 1), 0))
            coefficients[k, degree] = (feedback - Fraction(forcing, 2)) / (k * frequency)**2
    return [-energies[j] for j in range(1, through + 1)]


def main():
    examples = []
    for amplitude, frequency in ((0.04, 1), (0.4, 1), (2.0, 1), (4.0, 2)):
        shift = ground_shift(amplitude, frequency, 26)
        difference = abs(shift - ground_shift(amplitude, frequency, 18))
        assert difference < 1e-12
        a, b, c, d = fundamental_matrix(shift, amplitude, frequency)
        trace_error = abs(a + d - 2)
        determinant_error = abs(a*d - b*c - 1)
        assert trace_error < 1e-7 and determinant_error < 1e-7
        assert abs(b) > 1e-4 and 0 < shift < abs(amplitude)
        aa, _, _, dd = fundamental_matrix(0, amplitude, frequency)
        examples.append(dict(amplitude=amplitude, frequency=frequency, mean_shift=shift,
                             uncompensated_trace=aa+dd, compensated_trace=a+d,
                             trace_error=trace_error, determinant_error=determinant_error,
                             monodromy_upper_right=b, cutoff_difference=difference))

    fourth_order = {}
    for n in (1, 2, 3):
        coeffs = series(n)
        assert coeffs == [0, Fraction(1, 2*n*n), 0, Fraction(-7, 32*n**6)]
        fourth_order[str(n)] = [str(x) for x in coeffs]

    a = 0.004
    log_ratio = []
    for n in (1, 2):
        u, _, _, v = fundamental_matrix(0, a, n)
        observed = (u + v - 2) / a**2
        expected = -(2*pi)**2 / (2*n**2)
        assert abs(observed - expected) < 0.001
        log_ratio.append(dict(frequency=n, observed_coefficient=observed,
                              predicted_coefficient=expected))

    # q=-1 is a central trace-two holonomy with 2pi period; the free vacuum is noncentral.
    u, v, w, x = fundamental_matrix(-1., 0., 1)
    assert max(abs(u - 1), abs(x - 1), abs(v), abs(w)) < 1e-10
    result = dict(period=2*pi, cosine_ground_state=examples,
                  compensation_coefficients_orders_1_to_4=fourth_order,
                  uncompensated_trace_quadratic_test=log_ratio,
                  central_example_q_minus_one=dict(matrix=[u,v,w,x], target="identity"),
                  status="all numerical and rational assertions passed")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
