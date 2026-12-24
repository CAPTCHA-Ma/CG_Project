import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.collision.sphere_contacts as sc
from src.collision.sphere_contacts import (
    SphereProxyData,
    build_bidirectional_proxy_adjacency,
    build_vertex_contact_csr,
    compute_sphere_contact_reference,
    generate_candidate_pairs_cpu,
    make_sphere_contact_batch,
    make_sphere_device_contact,
)
from src.collision.collision import add_regularized_coulomb_friction_for_vertex
from src.solver import VBD_Solver
from src.solver.vbd_solver import ContactAccumulator


def _cuda_available():
    cp = sc.cp
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _proxy_data_issue_example():
    # physical vertices are non-contiguous: 2, 7, 9 inside a 10-vertex array
    return SphereProxyData(
        vertex_indices=np.array([2, 7, 9], dtype=np.int64),
        object_ids=np.array([0, 1, 2], dtype=np.int64),
        proxy_ids=np.array([0, 0, 0], dtype=np.int64),
        radii=np.array([0.5, 0.1, 0.1], dtype=np.float64),
        insets=np.zeros(3, dtype=np.float64),
        weights=np.ones(3, dtype=np.float64),
    )


def test_proxy_data_validation_and_effective_radius():
    data = SphereProxyData(
        vertex_indices=[0, 1],
        object_ids=[0, 1],
        proxy_ids=[0, 0],
        radii=[0.3, 0.2],
        insets=[0.05, 0.0],
        weights=[1.0, 2.0],
    )
    assert np.allclose(data.effective_radii(), [0.25, 0.2])

    with pytest.raises(ValueError):
        SphereProxyData(
            vertex_indices=[0],
            object_ids=[0],
            proxy_ids=[0],
            radii=[0.1],
            insets=[0.2],
            weights=[1.0],
        )


def test_spatial_hash_variable_radii_and_order_invariance():
    data = _proxy_data_issue_example()
    x = np.zeros((10, 3), dtype=np.float64)
    x[2] = [0.0, 0.0, 0.0]
    x[7] = [0.5, 0.0, 0.0]
    x[9] = [3.0, 0.0, 0.0]

    pairs_hash = generate_candidate_pairs_cpu(x, data)
    pairs_brute = generate_candidate_pairs_cpu(x, data, brute_force=True)

    assert np.array_equal(pairs_hash, pairs_brute)
    assert pairs_hash.tolist() == [[0, 1]]

    pairs_order_1 = generate_candidate_pairs_cpu(
        x, data, query_order=[2, 0, 1]
    )
    pairs_order_2 = generate_candidate_pairs_cpu(
        x, data, query_order=[1, 2, 0]
    )
    assert np.array_equal(pairs_order_1, pairs_hash)
    assert np.array_equal(pairs_order_2, pairs_hash)


def test_vertex_contact_csr_multi_neighbors_and_non_contiguous_vertices():
    data = SphereProxyData(
        vertex_indices=np.array([2, 7, 9], dtype=np.int64),
        object_ids=np.array([0, 1, 2], dtype=np.int64),
        proxy_ids=np.array([0, 0, 0], dtype=np.int64),
        radii=np.array([0.5, 0.1, 0.1], dtype=np.float64),
        insets=np.zeros(3),
        weights=np.ones(3),
    )
    x = np.zeros((10, 3), dtype=np.float64)
    x[2] = [0.0, 0.0, 0.0]
    x[7] = [0.5, 0.0, 0.0]
    x[9] = [0.0, 0.5, 0.0]

    pairs = generate_candidate_pairs_cpu(x, data)
    assert sorted(map(tuple, pairs.tolist())) == [(0, 1), (0,2)]

    indptr, self_p, other_p = build_vertex_contact_csr(pairs, data, 10)
    # vertex 2 owns proxy 0 and has two neighbors
    entries_v2 = list(zip(self_p[indptr[2]:indptr[3]].tolist(),
                          other_p[indptr[2]:indptr[3]].tolist()))
    assert entries_v2 == [(0, 1), (0, 2)]

    entries_v7 = list(zip(self_p[indptr[7]:indptr[8]].tolist(),
                          other_p[indptr[7]:indptr[8]].tolist()))
    assert entries_v7 == [(1, 0)]

    entries_v9 = list(zip(self_p[indptr[9]:indptr[10]].tolist(),
                          other_p[indptr[9]:indptr[10]].tolist()))
    assert entries_v9 == [(2, 0)]

    # bidirectional proxy adjacency
    a_indptr, a_indices = build_bidirectional_proxy_adjacency(pairs, 3)
    assert a_indices[a_indptr[0]:a_indptr[1]].tolist() == [1, 2]
    assert a_indices[a_indptr[1]:a_indptr[2]].tolist() == [0]
    assert a_indices[a_indptr[2]:a_indptr[3]].tolist() == [0]


def test_reference_bilateral_common_translation_zero_friction_coincident():
    data = SphereProxyData(
        vertex_indices=np.array([5, 9], dtype=np.int64),
        object_ids=np.array([0, 1], dtype=np.int64),
        proxy_ids=np.array([0, 0], dtype=np.int64),
        radii=np.array([0.1, 0.1], dtype=np.float64),
        insets=np.zeros(2),
        weights=np.ones(2),
    )
    pairs = np.array([[0, 1]], dtype=np.int64)
    x = np.zeros((10, 3), dtype=np.float64)
    x[5] = [0.0, 0.0, 0.0]
    x[9] = [0.15, 0.0, 0.0]
    x_prev = x.copy()

    f, H = compute_sphere_contact_reference(
        x, x_prev, 0.01, data, pairs=pairs, k_normal=1000.0, friction_mu=0.0
    )
    assert np.allclose(f[5] + f[9], 0.0, atol=1e-12)
    assert f[5, 0] < 0.0
    assert np.allclose(f[5, 1:], 0.0, atol=1e-12)
    assert np.allclose(H[5], H[9])
    assert H[5, 0, 0] > 0.0

    # common translation invariance
    shift = np.array([1.0, 2.0, 3.0])
    f_shift, H_shift = compute_sphere_contact_reference(
        x + shift,
        x_prev + shift,
        0.01,
        data,
        pairs=pairs,
        k_normal=1000.0,
        friction_mu=0.0,
    )
    assert np.allclose(f_shift, f)
    assert np.allclose(H_shift, H)

    # coincident centers fallback normal
    x_coincident = x.copy()
    x_coincident[9] = x_coincident[5]
    f_c, H_c = compute_sphere_contact_reference(
        x_coincident,
        x_coincident.copy(),
        0.01,
        data,
        pairs=pairs,
        k_normal=1000.0,
        friction_mu=0.0,
    )
    assert np.all(np.isfinite(f_c))
    assert np.all(np.isfinite(H_c))
    assert np.allclose(f_c[5] + f_c[9], 0.0, atol=1e-12)
    assert np.linalg.norm(f_c[5]) > 0.0


def test_reference_multi_neighbor_forces_sum():
    data = SphereProxyData(
        vertex_indices=np.array([2, 7, 9], dtype=np.int64),
        object_ids=np.array([0, 1, 2], dtype=np.int64),
        proxy_ids=np.array([0, 0, 0], dtype=np.int64),
        radii=np.array([0.5, 0.1, 0.1], dtype=np.float64),
        insets=np.zeros(3),
        weights=np.ones(3),
    )
    x = np.zeros((10, 3), dtype=np.float64)
    x[2] = [0.0, 0.0, 0.0]
    x[7] = [0.5, 0.0, 0.0]
    x[9] = [0.0, 0.5, 0.0]
    f, H = compute_sphere_contact_reference(
        x, x.copy(), 0.01, data, k_normal=1000.0, friction_mu=0.0
    )
    assert f[2, 0] < 0.0 and f[2, 1] < 0.0
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-10)
    assert np.all(np.isfinite(H))


def test_regularized_friction_anisotropic_hessian_finite_difference():
    class _Sink:
        def __init__(self):
            self.force = np.zeros((1, 3), dtype=np.float64)
            self.hessian = np.zeros((1, 3, 3), dtype=np.float64)

        def add_force_hessian(self, i, force, hessian):
            idx = int(i)
            self.force[idx] += np.asarray(force, dtype=np.float64)
            self.hessian[idx] += np.asarray(hessian, dtype=np.float64)

    x = np.zeros((1, 3), dtype=np.float64)
    dt = 0.01
    x_prev = x.copy()
    x_prev[0] = x[0] - dt * np.array([0.0, 1.0, 0.0])  # 切向滑动 +y
    n = np.array([-1.0, 0.0, 0.0], dtype=np.float64)   # 固定接触法向
    mu = 0.5
    load = 50.0
    eps_u = 1e-4

    sink = _Sink()
    add_regularized_coulomb_friction_for_vertex(
        0, x, x_prev, dt, n, sink, mu, load, eps_u
    )
    H = sink.hessian[0]

    assert sink.force[0, 1] < 0.0          # 摩擦力反对 +y 滑动
    assert H[1, 1] > 0.0                   # 沿滑动方向刚度
    assert H[2, 2] > H[1, 1]               # 垂直滑动方向刚度更大

    def eval_force(px):
        xx = x.copy()
        xx[0] = px
        s = _Sink()
        add_regularized_coulomb_friction_for_vertex(
            0, xx, x_prev, dt, n, s, mu, load, eps_u
        )
        return s.force[0]

    h = 1e-7
    for axis in (1, 2):
        d = np.zeros(3, dtype=np.float64)
        d[axis] = h
        fd = -(eval_force(x[0] + d) - eval_force(x[0] - d)) / (2.0 * h)
        assert np.allclose(fd, H[:, axis], rtol=1e-4, atol=1e-6)


def test_sphere_contact_batch_matches_reference():
    data = SphereProxyData(
        vertex_indices=np.array([5, 9], dtype=np.int64),
        object_ids=np.array([0, 1], dtype=np.int64),
        proxy_ids=np.array([0, 0], dtype=np.int64),
        radii=np.array([0.1, 0.1], dtype=np.float64),
        insets=np.zeros(2),
        weights=np.ones(2),
    )
    pairs = np.array([[0, 1]], dtype=np.int64)
    x = np.zeros((10, 3), dtype=np.float64)
    x[5] = [0.0, 0.0, 0.0]
    x[9] = [0.15, 0.0, 0.0]
    x_prev = x.copy()
    dt = 0.01
    k_normal = 1000.0
    friction_mu = 0.3

    f_ref, H_ref = compute_sphere_contact_reference(
        x, x_prev, dt, data, pairs=pairs, k_normal=k_normal, friction_mu=friction_mu
    )

    cb = make_sphere_contact_batch(
        data, pairs=pairs, k_normal=k_normal, friction_mu=friction_mu
    )
    for batch in ([5], [9], [5, 9]):
        vertices = np.asarray(batch, dtype=np.int64)
        gradient = np.zeros((len(batch), 3), dtype=np.float64)
        hessian = np.zeros((len(batch), 3, 3), dtype=np.float64)
        acc = ContactAccumulator(vertices, gradient, hessian)
        cb(x, vertices, acc, x_prev, dt)
        # ContactAccumulator does gradient -= force
        assert np.allclose(-gradient, f_ref[vertices])
        assert np.allclose(hessian, H_ref[vertices])


def _three_tet_scene():
    base = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        dtype=np.float64,
    )
    centers = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.15, 0.0, 0.0]),
        np.array([0.0, 0.15, 0.0]),
    ]
    rests = []
    tets = []
    vi = []
    obj = []
    for k, c in enumerate(centers):
        offset = 4 * k
        rests.append(base + c)
        tets.append(np.array([[0, 1, 2, 3]], dtype=np.int64) + offset)
        vi.append(offset)
        obj.append(k)
    rest = np.vstack(rests)
    tets = np.vstack(tets)
    data = SphereProxyData(
        vertex_indices=np.array(vi, dtype=np.int64),
        object_ids=np.array(obj, dtype=np.int64),
        proxy_ids=np.zeros(3, dtype=np.int64),
        radii=np.array([0.15, 0.15, 0.15], dtype=np.float64),
        insets=np.zeros(3),
        weights=np.ones(3),
    )
    return rest, tets, data


def test_cpu_three_ball_scene_with_sphere_contact_batch():
    rest, tets, data = _three_tet_scene()
    solver = VBD_Solver(
        rest, tets, mu=100.0, lambda_=500.0, damping=0.01, backend="cpu"
    )
    cb = make_sphere_contact_batch(
        data, pairs=None, k_normal=1000.0, friction_mu=0.3
    )
    x = rest.copy()
    v = np.zeros_like(x)
    for _ in range(3):
        x, v = solver.step(
            x,
            v,
            0.01,
            iterations=3,
            gravity=(0.0, 0.0, 0.0),
            contact_batch=cb,
        )
    assert np.all(np.isfinite(x))
    assert np.all(np.isfinite(v))


def test_make_sphere_device_contact_requires_cuda_when_unavailable():
    data = _proxy_data_issue_example()
    if _cuda_available():
        pytest.skip("CUDA is available; behavior covered by CUDA tests")
    with pytest.raises(RuntimeError):
        make_sphere_device_contact(data)


@pytest.mark.skipif(not _cuda_available(), reason="CuPy with NVIDIA CUDA device required")
def test_cuda_sphere_device_matches_cpu_fixed_snapshot():
    cp = sc.cp
    data = SphereProxyData(
        vertex_indices=np.array([2, 7, 9], dtype=np.int64),
        object_ids=np.array([0, 1, 2], dtype=np.int64),
        proxy_ids=np.array([0, 0, 0], dtype=np.int64),
        radii=np.array([0.5, 0.1, 0.1], dtype=np.float64),
        insets=np.zeros(3),
        weights=np.ones(3),
    )
    pairs = np.array([[0, 1], [0, 2]], dtype=np.int64)
    x = np.zeros((10, 3), dtype=np.float64)
    x[2] = [0.0, 0.0, 0.0]
    x[7] = [0.5, 0.0, 0.0]
    x[9] = [0.0, 0.5, 0.0]
    dt = 0.01
    x_prev = x.copy()
    x_prev[2] = [0.0, 0.0, 0.0] - dt * np.array([0.0, 0.2, 0.1])
    k_normal = 1000.0
    friction_mu = 0.3

    f_cpu, H_cpu = compute_sphere_contact_reference(
        x,
        x_prev,
        dt,
        data,
        pairs=pairs,
        k_normal=k_normal,
        friction_mu=friction_mu,
    )

    cb = make_sphere_device_contact(
        data,
        pairs=pairs,
        k_normal=k_normal,
        friction_mu=friction_mu,
    )
    vertices = cp.arange(10, dtype=cp.int32)
    x_gpu = cp.asarray(x, dtype=cp.float64)
    prev_gpu = cp.asarray(x_prev, dtype=cp.float64)
    f_gpu, H_gpu = cb(x_gpu, vertices, prev_gpu, dt)
    np.testing.assert_allclose(cp.asnumpy(f_gpu), f_cpu, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(cp.asnumpy(H_gpu), H_cpu, rtol=1e-6, atol=1e-8)


@pytest.mark.skipif(not _cuda_available(), reason="CuPy with NVIDIA CUDA device required")
def test_cuda_three_ball_scene_device_contact_only_and_order():
    cp = sc.cp
    rest, tets, data = _three_tet_scene()
    # candidate set invariant under query order
    p1 = generate_candidate_pairs_cpu(rest, data, query_order=[0, 1, 2])
    p2 = generate_candidate_pairs_cpu(rest, data, query_order=[2, 1, 0])
    assert np.array_equal(p1, p2)

    solver = VBD_Solver(
        rest,
        tets,
        mu=100.0,
        lambda_=500.0,
        damping=0.01,
        backend="cuda",
        cuda_dtype="float64",
    )
    cb = make_sphere_device_contact(
        data, pairs=None, k_normal=1000.0, friction_mu=0.3
    )
    x = cp.asarray(rest, dtype=cp.float64)
    v = cp.zeros_like(x)
    for _ in range(3):
        x, v = solver.step(
            x,
            v,
            0.01,
            iterations=3,
            gravity=(0.0, 0.0, 0.0),
            device_contact=cb,
        )
    assert bool(cp.all(cp.isfinite(x)))
    assert bool(cp.all(cp.isfinite(v)))

@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("distance", [0.0, 0.29], ids=["coincident", "first-contact"])
def test_sphere_step_snapshot_and_bilateral_force(backend, distance):
    if backend == "cuda" and not _cuda_available():
        pytest.skip("CuPy with NVIDIA CUDA device required")
    xp = np if backend == "cpu" else sc.cp
    data = SphereProxyData(
        vertex_indices=np.array([1, 0]), object_ids=np.array([0, 1]),
        proxy_ids=np.zeros(2, dtype=int), radii=np.full(2, 0.15),
        insets=np.zeros(2), weights=np.ones(2),
    )
    factory = make_sphere_contact_batch if backend == "cpu" else make_sphere_device_contact
    cb = factory(data, friction_mu=0.3)
    old = np.array([[0., 0., 0.], [0.31, 0.01, 0.]])
    predicted = np.array([[0., 0., 0.], [distance, 0., 0.]])
    previous = xp.asarray(old)
    x = xp.array(predicted)

    def evaluate(indices):
        vertices = xp.asarray(indices)
        if backend == "cuda":
            f, h = cb(x, vertices, previous, 0.01)
            return xp.asnumpy(f), xp.asnumpy(h)
        gradient = np.zeros((len(indices), 3))
        h = np.zeros((len(indices), 3, 3))
        cb(x, vertices, ContactAccumulator(vertices, gradient, h), previous, 0.01)
        return -gradient, h

    f_ref, h_ref = compute_sphere_contact_reference(
        predicted, old, 0.01, data, friction_mu=0.3,
    )
    f, h = evaluate([0, 1])
    np.testing.assert_allclose(abs(f[0, 0]), 1000 * (0.30 - distance))
    np.testing.assert_allclose(f.sum(axis=0), 0., atol=1e-10)
    np.testing.assert_allclose(f, f_ref)
    np.testing.assert_allclose(h, h_ref)

    # The first color moved. Its own contact clears, but its neighbor still
    # sees the predicted position and tangential velocity for this step.
    x[0, 1] = 1.
    np.testing.assert_allclose(evaluate([0])[0], 0.)
    f_other, h_other = evaluate([1])
    np.testing.assert_allclose(f_other, f_ref[1:])
    np.testing.assert_allclose(h_other, h_ref[1:])

    # Reusing both buffers in a new step must refresh the candidate set.
    cb.prepare_step(x, previous)
    x[0, 1] = 0.
    np.testing.assert_allclose(evaluate([0, 1])[0], 0.)
    cb.prepare_step(x, previous)
    np.testing.assert_allclose(evaluate([0, 1])[0], f_ref)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA required")
@pytest.mark.parametrize("case", ["empty", "boundary", "dense", "random"])
def test_device_grid_matches_brute_force(case, scalar_readbacks_only):
    from src.collision.spatial_hash_gpu import DeviceGrid

    cp = sc.cp
    rng = np.random.default_rng(612)
    x = {
        "empty": np.empty((0, 3)),
        "boundary": np.array([[-1., 0, 0], [-.25, 0, 0], [0., 0, 0], [.5, 0, 0],
                              [1., 0, 0], [1.000001, 0, 0]]),
        "dense": np.zeros((66, 3)),
        "random": rng.uniform(-1, 1, size=(127, 3)),
    }[case]
    n = len(x)
    r = rng.uniform(.05, .5, n)
    if case == "boundary":
        r = np.array([.5, .125, .25, .125, .25, .25])
    data = SphereProxyData(np.arange(n), np.arange(n) % 7, np.arange(n),
                           r, np.zeros(n), np.ones(n))
    expected = generate_candidate_pairs_cpu(x, data, brute_force=True, margin=.125)
    grid = DeviceGrid(data, cell_size=.25, margin=.125)
    positions = cp.asarray(x)
    for repeat in range(2):
        with scalar_readbacks_only():
            pairs = grid.pairs(positions)
        assert isinstance(pairs, cp.ndarray)
        assert sorted(map(tuple, pairs.get())) == list(map(tuple, expected))
        if case == "dense":
            assert grid.readbacks == (2 if repeat == 0 else 1)
