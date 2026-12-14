import numpy as np


def close(actual, expected, rtol=1e-8, atol=1e-8):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
