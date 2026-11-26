# spherical_bessel_functions_tools

Evaluates spherical Bessel functions of the first kind `j_n(x)` and the second kind `y_n(x)` for non-negative integer orders using recurrences on plain Python floats, with no third-party dependencies.

## Usage

```python
from spherical_bessel_functions_tools import (
    spherical_j,
    spherical_j_list,
    spherical_y,
    spherical_y_list,
)

j0 = spherical_j(0, 1.0)          # 0.8414709848078965
j2 = spherical_j(2, 2.0)          # 0.1984479490571466
j_values = spherical_j_list(3, 1.5)  # [j_0(1.5), j_1(1.5), j_2(1.5), j_3(1.5)]

y1 = spherical_y(1, 1.0)          # -0.5403023058681398
y_values = spherical_y_list(2, 2.5)  # [y_0(2.5), y_1(2.5), y_2(2.5)]
```

The four exported names are `spherical_j`, `spherical_j_list`, `spherical_y`, and `spherical_y_list`.

## Why this exists

Spherical Bessel functions appear in wave scattering, quantum mechanics, and heat conduction problems, but most numerical libraries expose them only through a much larger special-function stack. This package isolates the two scalar recurrences so that a caller can evaluate `j_n` and `y_n` on ordinary Python floats without pulling in NumPy or SciPy.

The central trade-off is numerical stability. The forward recurrence for `j_n` loses precision when `n` is larger than `x`, so `spherical_j` uses downward recurrence from a start order chosen to keep the trial solution below double-precision noise. The forward recurrence for `y_n` is stable, so `spherical_y` uses it directly. This means `spherical_j` costs slightly more work per call than a naive forward loop, but it returns useful values across the full range of orders rather than only the small-`n` regime.

## Awkward edge

`y_n(x)` diverges at `x = 0`. The functions `spherical_y` and `spherical_y_list` raise `ValueError` at `x = 0` rather than returning `inf` or `nan`, because a caller who reaches that point almost always has a bug upstream. `spherical_j` handles `x = 0` normally: `j_0(0) = 1` and `j_n(0) = 0` for `n >= 1`. Orders must be non-negative integers; a `float` order raises `TypeError` and a negative order raises `ValueError`.
