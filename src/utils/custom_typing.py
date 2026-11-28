"""Shared NumPy-oriented type aliases used across the Operwas codebase."""

from typing import Callable, Union

import numpy as np
import numpy.typing as npt

Connection = tuple[int, int, float]
Coordinate = tuple[float, float]
DataInterpolator = Callable[[float], float]

Numpy1dFloat = npt.NDArray[np.float64]
Numpy1dString = npt.NDArray[np.str_]
Numpy1dInt = npt.NDArray[np.int_]

Scalar = Union[int, float, str]
