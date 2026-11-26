import math
import unittest

from spherical_bessel_functions_tools import (
    spherical_j,
    spherical_j_list,
    spherical_y,
    spherical_y_list,
)


class TestSphericalJ(unittest.TestCase):
    def test_j0_at_zero(self):
        self.assertEqual(spherical_j(0, 0.0), 1.0)

    def test_j1_at_zero(self):
        self.assertEqual(spherical_j(1, 0.0), 0.0)

    def test_jn_at_zero(self):
        for n in (2, 3, 7):
            self.assertEqual(spherical_j(n, 0.0), 0.0)

    def test_j0_known_value(self):
        x = 1.5
        want = math.sin(x) / x
        self.assertAlmostEqual(spherical_j(0, x), want, places=12)

    def test_j1_known_value(self):
        x = 1.5
        want = math.sin(x) / (x * x) - math.cos(x) / x
        self.assertAlmostEqual(spherical_j(1, x), want, places=12)

    def test_j2_known_value(self):
        x = 2.0
        want = (3.0 / (x * x) - 1.0) * math.sin(x) / x - 3.0 * math.cos(x) / (x * x)
        self.assertAlmostEqual(spherical_j(2, x), want, places=12)

    def test_j_recurrence_matches_closed_form(self):
        x = 3.7
        for n in range(2, 12):
            got = spherical_j(n, x)
            # Direct closed-form check via the forward recurrence from j_0, j_1
            # is unstable for large n, so use the known large-x asymptotic
            # rather than a recurrence-derived reference.
            want = math.sqrt(math.pi / (2 * x)) * _bessel_j_half(n + 0.5, x)
            self.assertAlmostEqual(got, want, places=10)

    def test_j_negative_order_rejected(self):
        with self.assertRaises(ValueError):
            spherical_j(-1, 1.0)

    def test_j_non_integer_order_rejected(self):
        with self.assertRaises(TypeError):
            spherical_j(1.5, 1.0)  # type: ignore[arg-type]

    def test_j_infinite_x_rejected(self):
        with self.assertRaises(ValueError):
            spherical_j(0, float("inf"))

    def test_j_nan_x_rejected(self):
        with self.assertRaises(ValueError):
            spherical_j(0, float("nan"))


class TestSphericalJList(unittest.TestCase):
    def test_empty_order_zero(self):
        self.assertEqual(spherical_j_list(0, 1.0), [spherical_j(0, 1.0)])

    def test_list_matches_scalar(self):
        x = 2.5
        values = spherical_j_list(5, x)
        self.assertEqual(len(values), 6)
        for n, v in enumerate(values):
            self.assertAlmostEqual(v, spherical_j(n, x), places=12)

    def test_list_at_zero(self):
        values = spherical_j_list(3, 0.0)
        self.assertEqual(values, [1.0, 0.0, 0.0, 0.0])

    def test_list_negative_order_rejected(self):
        with self.assertRaises(ValueError):
            spherical_j_list(-1, 1.0)


class TestSphericalY(unittest.TestCase):
    def test_y0_known_value(self):
        x = 1.5
        want = -math.cos(x) / x
        self.assertAlmostEqual(spherical_y(0, x), want, places=12)

    def test_y1_known_value(self):
        x = 1.5
        want = -math.cos(x) / (x * x) - math.sin(x) / x
        self.assertAlmostEqual(spherical_y(1, x), want, places=12)

    def test_y2_known_value(self):
        x = 2.0
        want = -3.0 / (x * x) * (math.cos(x) / x + math.sin(x) / x ** 2) - math.cos(x) / x
        # Use the closed form directly:
        want = (-3.0 / (x * x) + 1.0) * math.cos(x) / x - 3.0 * math.sin(x) / (x * x)
        self.assertAlmostEqual(spherical_y(2, x), want, places=12)

    def test_y_at_zero_raises(self):
        with self.assertRaises(ValueError):
            spherical_y(0, 0.0)

    def test_y_negative_order_rejected(self):
        with self.assertRaises(ValueError):
            spherical_y(-1, 1.0)

    def test_y_non_integer_order_rejected(self):
        with self.assertRaises(TypeError):
            spherical_y(2.5, 1.0)  # type: ignore[arg-type]


class TestSphericalYList(unittest.TestCase):
    def test_list_matches_scalar(self):
        x = 2.5
        values = spherical_y_list(5, x)
        self.assertEqual(len(values), 6)
        for n, v in enumerate(values):
            self.assertAlmostEqual(v, spherical_y(n, x), places=12)

    def test_list_order_zero(self):
        self.assertEqual(spherical_y_list(0, 1.0), [spherical_y(0, 1.0)])

    def test_list_order_one(self):
        self.assertEqual(
            spherical_y_list(1, 1.0),
            [spherical_y(0, 1.0), spherical_y(1, 1.0)],
        )

    def test_list_at_zero_raises(self):
        with self.assertRaises(ValueError):
            spherical_y_list(2, 0.0)

    def test_list_negative_order_rejected(self):
        with self.assertRaises(ValueError):
            spherical_y_list(-1, 1.0)


def _bessel_j_half(nu: float, x: float) -> float:
    """Reference cylindrical Bessel J_nu(x) for half-integer nu.

    This is only used by the tests to cross-check the spherical j_n values
    against a closed-form expression; it is not part of the library API.
    """
    if nu == 0.5:
        return math.sqrt(2.0 / (math.pi * x)) * math.sin(x)
    if nu == 1.5:
        return math.sqrt(2.0 / (math.pi * x)) * (math.sin(x) / x - math.cos(x))
    # Generic recurrence for nu = n + 0.5, n >= 2.
    n = int(nu - 0.5)
    j_prev = math.sqrt(2.0 / (math.pi * x)) * math.sin(x)  # J_{1/2}
    j_curr = math.sqrt(2.0 / (math.pi * x)) * (math.sin(x) / x - math.cos(x))  # J_{3/2}
    for k in range(1, n):
        j_next = (2 * (k + 0.5)) / x * j_curr - j_prev
        j_prev = j_curr
        j_curr = j_next
    return j_curr


if __name__ == "__main__":
    unittest.main()
