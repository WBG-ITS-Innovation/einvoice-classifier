from __future__ import annotations

from collections.abc import Sequence

import numpy

MIN_CALIBRATION_ROWS = 8


def fit_isotonic(scores: Sequence[float], correct: Sequence[bool]) -> dict | None:
    if len(scores) < MIN_CALIBRATION_ROWS or len(set(scores)) < 2:
        return None
    from sklearn.isotonic import IsotonicRegression

    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    fitted = model.fit_transform(
        numpy.asarray(scores, dtype=numpy.float64),
        numpy.asarray(correct, dtype=numpy.float64),
    )
    x, y = [], []
    for raw, mapped in sorted(zip(scores, fitted)):
        if x and raw <= x[-1]:
            continue
        x.append(float(raw))
        y.append(float(mapped))
    if len(x) < 2:
        return None
    return {"method": "isotonic", "x": x, "y": y}


__all__ = ["MIN_CALIBRATION_ROWS", "fit_isotonic"]
