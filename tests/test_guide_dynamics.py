import numpy as np
import pytest

from src.geometry.test_meshes import make_icosphere
from src.solver.guide_dynamics import attachments, feasible_plane, finish_lengths, integrate


@pytest.mark.parametrize("count", [100, 162, 200])
def test_attached_to_translated_sphere(count):
    v, f = make_icosphere(.82, 2)
    idx, weights = attachments(v + [3, 4, 5], f, count)
    assert weights.min() >= -1e-5
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
    roots = (v[idx]*weights[..., None]).sum(axis=1)
    assert np.min(np.linalg.norm(roots, axis=1)) > .79
    if count == len(v):
        np.testing.assert_allclose(roots, v, atol=1e-6)


def test_bend_release_and_length():
    t = np.linspace(0, 1, 6)
    rest = np.stack([.035*t*t, 0*t, .215*t], axis=1)[None]
    plane = feasible_plane(np, rest, np.array([[[0.,0.,.14]]]), np.array([[[0.,0.,-1.]]]))
    x = prev = rest.copy()
    for step in range(45):
        planes = (plane,) if step < 15 else ()
        new = integrate(np, x, prev, rest, planes, 4)
        finish_lengths(np, new, rest)
        prev, x = x, new
        np.testing.assert_allclose(x[:,0], rest[:,0])
        np.testing.assert_allclose(np.linalg.norm(np.diff(x,axis=1),axis=2),
                                   np.linalg.norm(np.diff(rest,axis=1),axis=2))
        if step == 14:
            assert x[0,-1,0] > .07 and x[0,-1,2] < .17
    # The bending term smooths the pre-curved middle of the chain even
    # without contact. Check tip recovery and individual node displacement.
    assert np.linalg.norm(x[:, -1]-rest[:, -1]) < .001
    assert np.linalg.norm(x-rest, axis=2).max() < .006


def test_cuda_sequential_release_and_node_contacts():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("No CUDA device")
    from src.solver.guide_dynamics import Guides
    v, f = make_icosphere(.82, 2)
    archive = dict(sdf_origin=np.array([-3.,-3.,-3.]), sdf_cell=1.,
                   sdf_data=np.ones((7,7,7)))
    solver = Guides(v, f, 162, 6, archive)
    solver.step(cp.asarray(v[None]))
    x, rest, hits = solver.step(cp.asarray(np.stack([v,v+[1.65,0,0]]),dtype="f"))
    assert hits > 0
    assert x.shape == (324,6,3)
    assert bool(cp.isfinite(x).all())
    cp.testing.assert_allclose(x[:,0], rest[:,0])
    assert float(cp.abs(x-rest).max()) > .001
