"""Scalar and array-like evaluation of spherical Bessel functions.

The functions here use the standard three-term recurrences:

    j_{n+1}(x) = (2n + 1) / x * j_n(x) - j_{n-1}(x)
    y_{n+1}(x) = (2n + 1) / x * y_n(x) - y_{n-1}(x)

For j_n the forward recurrence is numerically unstable for n larger than x,
so we evaluate j_n by downward recurrence from a sufficiently large starting
order.  For y_n the forward recurrence is stable and is used directly.

All functions work on plain Python floats.  Complex arguments are not
supported; the caller should use a dedicated complex library for those.
"""

from __future__ import annotations

import math

__all__ = [
    "spherical_j",
    "spherical_j_list",
    "spherical_y",
    "spherical_y_list",
]

_PI_2 = math.pi / 2.0


def _check_order(n: int) -> None:
    """Validate the order argument.

    The recurrences only make sense for non-negative integer orders, so we
    reject anything else early instead of letting a confusing math domain
    error surface later.
    """
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("order n must be an int")
    if n < 0:
        raise ValueError("order n must be non-negative")


def _check_x(x: float) -> None:
    """Validate the argument.

    The recurrences divide by x, so x == 0 is handled separately by each
    function rather than being allowed through to produce a ZeroDivisionError.
    """
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError("x must be a real number")
    if math.isnan(x) or math.isinf(x):
        raise ValueError("x must be finite")


def _j0(x: float) -> float:
    """j_0(x) = sin(x) / x, with the removable singularity at 0."""
    if x == 0.0:
        return 1.0
    return math.sin(x) / x


def _j1(x: float) -> float:
    """j_1(x) = sin(x) / x**2 - cos(x) / x, with the limit at 0."""
    if x == 0.0:
        return 0.0
    return math.sin(x) / (x * x) - math.cos(x) / x


def _y0(x: float) -> float:
    """y_0(x) = -cos(x) / x.  Undefined at x == 0."""
    if x == 0.0:
        raise ValueError("y_n(x) is undefined at x = 0")
    return -math.cos(x) / x


def _y1(x: float) -> float:
    """y_1(x) = -cos(x) / x**2 - sin(x) / x."""
    if x == 0.0:
        raise ValueError("y_n(x) is undefined at x = 0")
    return -math.cos(x) / (x * x) - math.sin(x) / x


def spherical_j(n: int, x: float) -> float:
    """Return the spherical Bessel function of the first kind j_n(x).

    For small orders the closed-form expressions are used directly.  For
    larger orders the value is obtained by downward recurrence, which avoids
    the catastrophic cancellation that forward recurrence suffers when n is
    comparable to or larger than x.
    """
    _check_order(n)
    _check_x(x)
    if x == 0.0:
        return 1.0 if n == 0 else 0.0
    if n == 0:
        return _j0(x)
    if n == 1:
        return _j1(x)
    return _j_recurrence(n, x)


def _j_recurrence(n: int, x: float) -> float:
    """Evaluate j_n(x) by downward recurrence from a large start order.

    The starting order is chosen so that the trial solution has decayed well
    below double precision by the time we reach n; this is the standard
    Miller-style approach for the spherical Bessel functions.
    """
    start = n + 40 + int(math.sqrt(n))
    # Unnormalised downward recurrence: j_{k-1} = (2k + 1) / x * j_k - j_{k+1}.
    j_next = 0.0
    j_curr = 1.0
    j_n = 0.0
    for k in range(start, 0, -1):
        j_prev = (2 * k + 1) / x * j_curr - j_next
        j_next = j_curr
        j_curr = j_prev
        if k - 1 == n:
            j_n = j_prev
    # j_curr now holds the unnormalised j_0; normalise with the exact value.
    scale = _j0(x) / j_curr
    return j_n * scale


def spherical_j_list(n_max: int, x: float) -> list[float]:
    """Return [j_0(x), j_1(x), ..., j_n_max(x)].

    A list is returned rather than a generator so that callers can index it
    and so that the recurrence is evaluated exactly once per order.
    """
    _check_order(n_max)
    _check_x(x)
    return [spherical_j(k, x) for k in range(n_max + 1)]


def spherical_y(n: int, x: float) -> float:
    """Return the spherical Bessel function of the second kind y_n(x).

    The forward recurrence for y_n is stable, so we start from the closed
    forms for y_0 and y_1 and step upward.  y_n(x) is undefined at x = 0.
    """
    _check_order(n)
    _check_x(x)
    if x == 0.0:
        raise ValueError("y_n(x) is undefined at x = 0")
    if n == 0:
        return _y0(x)
    if n == 1:
        return _y1(x)
    y_prev = _y0(x)
    y_curr = _y1(x)
    for k in range(1, n):
        y_next = (2 * k + 1) / x * y_curr - y_prev
        y_prev = y_curr
        y_curr = y_next
    return y_curr


def spherical_y_list(n_max: int, x: float) -> list[float]:
    """Return [y_0(x), y_1(x), ..., y_n_max(x)].

    Computed with a single forward recurrence sweep, which is cheaper than
    calling spherical_y for each order independently.
    """
    _check_order(n_max)
    _check_x(x)
    if x == 0.0:
        raise ValueError("y_n(x) is undefined at x = 0")
    values = [_y0(x), _y1(x)]
    for k in range(1, n_max):
        values.append((2 * k + 1) / x * values[-1] - values[-2])
    return values[: n_max + 1]
