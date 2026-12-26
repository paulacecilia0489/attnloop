"""Checks the fast kernels against reference implementations."""
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

from attnloop import riemann as rm
from attnloop.config import PipelineConfig
from attnloop.dsp import FilterBank, RingBuffer, StreamingSOS

rng = np.random.default_rng(0)


def _spd(n=8, k=5):
    X = rng.standard_normal((k, 250, n))
    return np.array([x.T @ x / 250 + 0.1 * np.eye(n) for x in X])


def test_oas_matches_sklearn():
    from sklearn.covariance import oas

    X = rng.standard_normal((250, 8)) @ rng.standard_normal((8, 8))
    np.testing.assert_allclose(rm.oas_cov(X), oas(X)[0], rtol=1e-10, atol=1e-10)


def test_riemann_matches_pyriemann():
    try:
        from pyriemann.geometry.distance import distance_riemann
        from pyriemann.geometry.geodesic import geodesic_riemann
        from pyriemann.geometry.mean import mean_riemann
        from pyriemann.geometry.tangentspace import tangent_space
    except ImportError:
        from pyriemann.utils.distance import distance_riemann
        from pyriemann.utils.geodesic import geodesic_riemann
        from pyriemann.utils.mean import mean_riemann
        from pyriemann.utils.tangentspace import tangent_space

    C = _spd()
    assert np.isclose(rm.distance(C[0], C[1]), distance_riemann(C[0], C[1]))
    np.testing.assert_allclose(rm.geodesic(C[0], C[1], 0.3), geodesic_riemann(C[0], C[1], 0.3),
                               rtol=1e-8, atol=1e-10)
    M = mean_riemann(C)
    np.testing.assert_allclose(rm.mean_riemann(C), M, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(rm.tangent(C, rm.invsqrtm(M)), tangent_space(C, M, metric="riemann"),
                               rtol=1e-6, atol=1e-8)


def test_streaming_filter_equals_one_shot():
    cfg = PipelineConfig()
    x = rng.standard_normal((2000, 4)) + 50
    one = StreamingSOS(FilterBank(250, cfg).bands[1].sos)
    ref = one(x)
    chunked = StreamingSOS(one.sos)
    out = np.vstack([chunked(c) for c in np.array_split(x, [1, 7, 8, 300, 301, 1500])])
    np.testing.assert_allclose(out, ref, atol=1e-10)


def test_ring_buffer_order():
    rb = RingBuffer(5, 1)
    for chunk in ([1, 2], [3], [4, 5, 6, 7], [8]):
        rb.extend(np.array(chunk, float)[:, None])
    assert rb.view().ravel().tolist() == [4, 5, 6, 7, 8]
    rb.extend(np.arange(20, 32, dtype=float)[:, None])
    assert rb.view().ravel().tolist() == [27, 28, 29, 30, 31]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
