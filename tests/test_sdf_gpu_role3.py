import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.collision.sdf_gpu as sdf_gpu
from src.collision.sdf_gpu import (
    compute_sdf_contact_reference_np,
    extract_sdf_arrays,
    make_combined_device_contact,
    make_sdf_device_contact,
    sdf_contact_terms_xp,
    trilinear_sdf_batch,
)
from src.geometry.sdf import SDF
from src.collision.sphere_contacts import SphereProxyData


def _cuda_available():
    cp = sdf_gpu.cp
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _grid_sdf(shape=(12, 12, 12), cell=0.1, origin=(0.0, 0.0, 0.0), fn=None):
    nx, ny, nz = shape
    origin = np.asarray(origin, dtype=np.float64)
    xs = origin[0] + np.arange(nx) * cell
    ys = origin[1] + np.arange(ny) * cell
    zs = origin[2] + np.arange(nz) * cell
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    data = fn(X, Y, Z).astype(np.float64)
    return SDF(origin, float(cell), data), X, Y, Z


def test_extract_sdf_arrays_instance_and_mapping():
    sdf, _, _, _ = _grid_sdf(fn=lambda X, Y, Z: Z - 0.5)
    o, c, d = extract_sdf_arrays(sdf)
    assert np.allclose(o, sdf.origin)
    assert c == pytest.approx(sdf.cell)
    assert np.array_equal(d, sdf.data)

    o2, c2, d2 = extract_sdf_arrays(
        {"sdf_origin": sdf.origin, "sdf_cell": sdf.cell, "sdf_data": sdf.data}
    )
    assert np.allclose(o2, sdf.origin)
    assert c2 == pytest.approx(sdf.cell)
    assert np.array_equal(d2, sdf.data)


def test_trilinear_sdf_matches_cpu_sampling_boundary_outside():
    sdf, X, Y, Z = _grid_sdf(
        shape=(10, 10, 10),
        cell=0.1,
        fn=lambda X, Y, Z: np.sqrt(
            (X - 0.45) ** 2 + (Y - 0.45) ** 2 + (Z - 0.45) ** 2
        ) - 0.3,
    )

    nodes = sdf.origin + sdf.cell * np.array(
        [[0, 0, 0], [3, 4, 5], [7, 8, 6]], dtype=np.float64
    )
    inside = np.array(
        [[0.13, 0.27, 0.41], [0.78, 0.52, 0.33], [0.22, 0.67, 0.71]],
        dtype=np.float64,
    )
    boundary = np.array(
        [
            sdf.origin,
            sdf.origin + sdf.cell * np.array([9, 9, 9]),
            sdf.origin - 0.5 * sdf.cell,
            sdf.origin + sdf.cell * np.array([9.5, 9.5, 9.5]),
        ],
        dtype=np.float64,
    )
    outside = np.array(
        [
            sdf.origin - 10.0 * sdf.cell,
            sdf.origin + 20.0 * sdf.cell,
        ],
        dtype=np.float64,
    )

    # 内部网格点与采样节点：距离与解析梯度都应与 CPU 完全一致
    for pts in (nodes, inside):
        d_ref, g_ref = sdf.query_sdf(pts)
        d_got, g_got = trilinear_sdf_batch(
            np, pts, sdf.origin, sdf.cell, sdf.data
        )
        np.testing.assert_allclose(d_got, d_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g_got, g_ref, rtol=1e-12, atol=1e-12)

    # 边界与域外点：距离必须一致；最大边界节点的单侧差分在 CPU/GPU
    # 之间可能因浮点舍入到 nx-1 的左右而不同，因此只检查梯度有限。
    for pts in (boundary, outside):
        d_ref, _ = sdf.query_sdf(pts)
        d_got, g_got = trilinear_sdf_batch(
            np, pts, sdf.origin, sdf.cell, sdf.data
        )
        np.testing.assert_allclose(d_got, d_ref, rtol=1e-12, atol=1e-12)
        assert np.all(np.isfinite(g_got))

def test_trilinear_sdf_zero_gradient_constant_field():
    origin = np.zeros(3)
    cell = 0.1
    data = np.ones((6, 6, 6), dtype=np.float64)
    pts = np.array([[0.25, 0.25, 0.25], [0.01, 0.59, 0.33]])
    d, g = trilinear_sdf_batch(np, pts, origin, cell, data)
    assert np.allclose(d, 1.0)
    assert np.allclose(g, 0.0)

    force, hessian = sdf_contact_terms_xp(
        np, pts, pts.copy(), 0.01, origin, cell, data, k_sdf=1000.0
    )
    assert np.allclose(force, 0.0)
    assert np.allclose(hessian, 0.0)
    assert np.all(np.isfinite(force)) and np.all(np.isfinite(hessian))


def test_sdf_contact_hollow_shell_cavity_and_wall():
    r_mid = 0.275
    half = 0.075
    sdf, _, _, _ = _grid_sdf(
        shape=(12, 12, 12),
        cell=0.08,
        origin=(0.0, 0.0, 0.0),
        fn=lambda X, Y, Z: np.abs(
            np.sqrt((X - 0.44) ** 2 + (Y - 0.44) ** 2 + (Z - 0.44) ** 2)
            - r_mid
        ) - half,
    )

    before = sdf.data.copy()

    # cavity center: positive distance, no force
    x_cavity = np.array([[0.44, 0.44, 0.44]], dtype=np.float64)
    f_c, H_c = compute_sdf_contact_reference_np(
        x_cavity, x_cavity.copy(), 0.01, sdf, k_sdf=1000.0, friction_mu=0.0
    )
    assert np.allclose(f_c, 0.0)
    assert np.allclose(H_c, 0.0)

    # inside shell wall: negative distance, restoration pushes out of material
    x_wall = np.array([[0.44 + 0.275, 0.44, 0.44]], dtype=np.float64)
    f_w, H_w = compute_sdf_contact_reference_np(
        x_wall, x_wall.copy(), 0.01, sdf, k_sdf=1000.0, friction_mu=0.0
    )
    d_w, g_w = sdf.query_sdf(x_wall)
    assert d_w[0] < 0.0
    assert np.dot(f_w[0], g_w[0]) > 0.0
    assert np.linalg.norm(f_w[0]) > 0.0
    assert np.allclose(H_w[0], H_w[0].T)

    # obstacle data stays fixed
    assert np.array_equal(sdf.data, before)


def test_sdf_contact_friction_anisotropic_hessian():
    sdf, _, _, _ = _grid_sdf(
        shape=(10, 10, 10),
        cell=0.1,
        fn=lambda X, Y, Z: Z - 0.5,
    )
    dt = 0.01
    x = np.array([[0.35, 0.35, 0.45]], dtype=np.float64)
    x_prev = x.copy()
    x_prev[0, 0] -= dt * 1.0  # slide along +x

    f, H = compute_sdf_contact_reference_np(
        x,
        x_prev,
        dt,
        sdf,
        k_sdf=1000.0,
        friction_mu=0.5,
        eps_u=1e-4,
    )
    assert f[0, 0] < 0.0
    assert H[0, 0, 0] > 0.0
    assert H[0, 1, 1] > H[0, 0, 0]
    assert np.allclose(H[0], H[0].T)


def test_make_sdf_device_contact_requires_cuda_when_unavailable():
    sdf, _, _, _ = _grid_sdf(fn=lambda X, Y, Z: Z - 0.5)
    if _cuda_available():
        pytest.skip("CUDA is available; behavior covered by CUDA tests")
    with pytest.raises(RuntimeError):
        make_sdf_device_contact(sdf)


@pytest.mark.skipif(not _cuda_available(), reason="CuPy with NVIDIA CUDA device required")
def test_cuda_sdf_device_matches_cpu_reference():
    cp = sdf_gpu.cp
    sdf, _, _, _ = _grid_sdf(
        shape=(12, 12, 12),
        cell=0.08,
        fn=lambda X, Y, Z: np.sqrt(
            (X - 0.44) ** 2 + (Y - 0.44) ** 2 + (Z - 0.44) ** 2
        ) - 0.3,
    )
    dt = 0.01
    x = np.array(
        [[0.44, 0.44, 0.44], [0.44, 0.44, 0.2], [0.1, 0.5, 0.5]],
        dtype=np.float64,
    )
    x_prev = x.copy()
    x_prev[1, 0] -= dt * 0.5

    f_ref, H_ref = compute_sdf_contact_reference_np(
        x,
        x_prev,
        dt,
        sdf,
        k_sdf=1000.0,
        friction_mu=0.3,
        eps_u=1e-8,
        plane_y=0.05,
        k_plane=500.0,
    )

    cb = make_sdf_device_contact(
        sdf,
        k_sdf=1000.0,
        friction_mu=0.3,
        eps_u=1e-8,
        plane_y=0.05,
        k_plane=500.0,
    )
    verts = cp.arange(3, dtype=cp.int32)
    x_g = cp.asarray(x, dtype=cp.float64)
    prev_g = cp.asarray(x_prev, dtype=cp.float64)
    f_g, H_g = cb(x_g, verts, prev_g, dt)
    np.testing.assert_allclose(cp.asnumpy(f_g), f_ref, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(cp.asnumpy(H_g), H_ref, rtol=1e-6, atol=1e-8)


@pytest.mark.skipif(not _cuda_available(), reason="CuPy with NVIDIA CUDA device required")
def test_combined_gpu_sdf_and_sphere_no_cpu_query():
    cp = sdf_gpu.cp

    class _SDFSpy:
        def __init__(self, sdf):
            self.origin = sdf.origin
            self.cell = sdf.cell
            self.data = sdf.data
            self.query_calls = 0

        def query_sdf(self, x):
            self.query_calls += 1
            raise AssertionError("CPU SDF query called during GPU contact")

    base_sdf, _, _, _ = _grid_sdf(
        shape=(10, 10, 10),
        cell=0.1,
        fn=lambda X, Y, Z: np.sqrt(
            (X - 0.45) ** 2 + (Y - 0.45) ** 2 + (Z - 0.45) ** 2
        ) - 0.25,
    )
    spy = _SDFSpy(base_sdf)

    data = SphereProxyData(
        vertex_indices=np.array([0, 2], dtype=np.int64),
        object_ids=np.array([0, 1], dtype=np.int64),
        proxy_ids=np.array([0, 0], dtype=np.int64),
        radii=np.array([0.15, 0.15], dtype=np.float64),
        insets=np.zeros(2),
        weights=np.ones(2),
    )
    pairs = np.array([[0, 1]], dtype=np.int64)

    cb = make_combined_device_contact(
        sdf=spy,
        sphere_data=data,
        pairs=pairs,
        plane_y=0.0,
        k_plane=500.0,
        k_sdf=1000.0,
        k_sphere=1000.0,
        friction_mu=0.2,
        sphere_friction_mu=0.2,
    )

    x = cp.asarray(
        [[0.4, 0.4, 0.4], [0.4, 0.4, 0.4], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        dtype=cp.float64,
    )
    prev = x.copy()
    verts = cp.arange(4, dtype=cp.int32)
    f, H = cb(x, verts, prev, 0.01)
    # Duplicate positions have identical SDF forces. Only the two
    # proxy vertices should receive the additional sphere response.
    delta = f[[0, 2]] - f[[1, 3]]
    assert bool(cp.linalg.norm(delta[0]) > 0)
    cp.testing.assert_allclose(delta[0], -delta[1], atol=1e-10)
    assert bool(cp.all(cp.isfinite(f)))
    assert bool(cp.all(cp.isfinite(H)))
    assert spy.query_calls == 0
