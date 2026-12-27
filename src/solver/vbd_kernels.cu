#ifdef VBD_DOUBLE
using Real = double;
constexpr Real jacobi_tolerance = 1e-15;
#else
using Real = float;
constexpr Real jacobi_tolerance = 1e-7f;
#endif

__device__ void cofactor(const Real f[9], Real c[9]) {
    for (int column = 0; column < 3; ++column) {
        int j = (column + 1) % 3;
        int k = (column + 2) % 3;
        c[column] = f[3 + j] * f[6 + k] - f[6 + j] * f[3 + k];
        c[3 + column] = f[6 + j] * f[k] - f[j] * f[6 + k];
        c[6 + column] = f[j] * f[3 + k] - f[3 + j] * f[k];
    }
}

__device__ Real det(const Real f[9], const Real c[9]) {
    return f[0] * c[0] + f[3] * c[3] + f[6] * c[6];
}

__device__ void multiply(const Real a[9], const Real b[3], Real result[3]) {
    for (int row = 0; row < 3; ++row) {
        result[row] = a[3 * row] * b[0] + a[3 * row + 1] * b[1] + a[3 * row + 2] * b[2];
    }
}

__device__ Real dot(const Real a[3], const Real b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ void deformation(const Real *x, const int *vertices, const Real *dm_inv, Real *f) {
    for (int row = 0; row < 3; ++row) {
        const Real origin = x[3 * vertices[0] + row];
        Real edges[3] = {
            x[3 * vertices[1] + row] - origin,
            x[3 * vertices[2] + row] - origin,
            x[3 * vertices[3] + row] - origin
        };
        for (int col = 0; col < 3; ++col) {
            f[3 * row + col] = edges[0] * dm_inv[col] + edges[1] * dm_inv[3 + col]
                             + edges[2] * dm_inv[6 + col];
        }
    }
}

extern "C" __global__ void initialize_tets(
    int count, const int *tets, const Real *dm_inv, const Real *x_previous,
    const Real *x, Real min_j, Real *previous_f, Real *previous_cof,
    Real *f, int *restore, const int *tet_owner
) {
    int elem = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem >= count) return;
    Real *old = previous_f + 9 * elem;
    Real *old_cof = previous_cof + 9 * elem;
    Real *current = f + 9 * elem;
    deformation(x_previous, tets + 4 * elem, dm_inv + 9 * elem, old);
    deformation(x, tets + 4 * elem, dm_inv + 9 * elem, current);
    cofactor(old, old_cof);
    if (min_j > 0) {
        Real current_cof[9];
        cofactor(current, current_cof);
        if (det(current, current_cof) < fmin(det(old, old_cof), min_j))
            atomicExch(restore + (tet_owner ? tet_owner[elem] : 0), 1);
    }
}

__device__ void add_rank_one(Real h[9], Real scale, const Real v[3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            h[i * 3 + j] += scale * v[i] * v[j];
}

__device__ void solve_cholesky(const Real a[9], const Real g[3], Real x[3]) {
    Real l00 = sqrt(a[0]);
    Real l10 = a[3] / l00, l20 = a[6] / l00;
    Real l11 = sqrt(a[4] - l10 * l10);
    Real l21 = (a[7] - l20 * l10) / l11;
    Real l22 = sqrt(a[8] - l20 * l20 - l21 * l21);
    Real y0 = -g[0] / l00;
    Real y1 = (-g[1] - l10 * y0) / l11;
    Real y2 = (-g[2] - l20 * y0 - l21 * y1) / l22;
    x[2] = y2 / l22;
    x[1] = (y1 - l21 * x[2]) / l11;
    x[0] = (y0 - l10 * x[1] - l20 * x[2]) / l00;
}

__device__ void jacobi_rotate(Real a[9], Real vectors[9], int p, int q, Real tolerance) {
    Real apq = a[3 * p + q];
    if (fabs(apq) <= tolerance) return;
    Real tau = (a[3 * q + q] - a[3 * p + p]) / (2 * apq);
    Real t = copysign(Real(1), tau) / (fabs(tau) + hypot(Real(1), tau));
    Real c = 1 / sqrt(1 + t * t), s = t * c;
    a[3 * p + p] -= t * apq;
    a[3 * q + q] += t * apq;
    a[3 * p + q] = a[3 * q + p] = 0;
    int r = 3 - p - q;
    Real rp = a[3 * r + p], rq = a[3 * r + q];
    a[3 * r + p] = a[3 * p + r] = c * rp - s * rq;
    a[3 * r + q] = a[3 * q + r] = s * rp + c * rq;
    for (int i = 0; i < 3; ++i) {
        Real vp = vectors[3 * i + p], vq = vectors[3 * i + q];
        vectors[3 * i + p] = c * vp - s * vq;
        vectors[3 * i + q] = s * vp + c * vq;
    }
}

__device__ void solve_local(Real a[9], const Real g[3], Real relative_floor, Real delta[3]) {
    Real upper = 0, lower = a[0];
    for (int i = 0; i < 3; ++i) {
        Real radius = 0;
        for (int j = 0; j < 3; ++j)
            if (i != j) radius += fabs(a[3 * i + j]);
        upper = fmax(upper, fabs(a[4 * i]) + radius);
        lower = fmin(lower, a[4 * i] - radius);
    }
    // Gershgorin bounds let well-conditioned SPD systems skip the eigensolve.
    if (lower > fmax(relative_floor, jacobi_tolerance) * upper) {
        solve_cholesky(a, g, delta);
        return;
    }
    Real vectors[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sweep = 0; sweep < 8; ++sweep) {
        if (fmax(fabs(a[1]), fmax(fabs(a[2]), fabs(a[5]))) <= jacobi_tolerance * upper) break;
        jacobi_rotate(a, vectors, 0, 1, jacobi_tolerance * upper);
        jacobi_rotate(a, vectors, 0, 2, jacobi_tolerance * upper);
        jacobi_rotate(a, vectors, 1, 2, jacobi_tolerance * upper);
    }
    Real scale = fmax(fabs(a[0]), fmax(fabs(a[4]), fabs(a[8])));
    Real floor = fmax(relative_floor * scale, Real(VBD_MIN_NORMAL));
    delta[0] = delta[1] = delta[2] = 0;
    for (int j = 0; j < 3; ++j) {
        Real projection = -(vectors[j] * g[0] + vectors[3 + j] * g[1] + vectors[6 + j] * g[2]);
        projection /= fmax(a[4 * j], floor);
        for (int i = 0; i < 3; ++i) delta[i] += vectors[3 * i + j] * projection;
    }
}

extern "C" __global__ void relax_color(
    int count, const int *vertices, const int *offsets, const int *elements,
    const Real *shape_gradients, const Real *volumes, const Real *masses,
    const Real *predicted, const Real *previous_f, const Real *previous_cof,
    const Real *forces, const Real *contact_hessians, int has_contact,
    Real inv_dt2, Real mu, Real lambda, Real damping_rate, Real min_j,
    Real relative_floor, Real *x, Real *f, const int *vertex_owner, const Real *materials,
    const Real *material_scale
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    int vertex = vertices[row];
    // All tetrahedra incident to this vertex belong to the same solid.
    if (vertex_owner) {
        int body = vertex_owner[vertex];
        mu = materials[2 * body];
        lambda = materials[2 * body + 1];
    }
    const Real base_mu = mu, base_lambda = lambda;
    Real inertia = masses[vertex] * inv_dt2;
    Real g[3];
    Real h[9] = {inertia, 0, 0, 0, inertia, 0, 0, 0, inertia};
    for (int axis = 0; axis < 3; ++axis)
        g[axis] = inertia * (x[3 * vertex + axis] - predicted[3 * vertex + axis]);
    if (has_contact) {
        for (int axis = 0; axis < 3; ++axis) g[axis] -= forces[3 * row + axis];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                h[3 * i + j] += (contact_hessians[9 * row + 3 * i + j]
                               + contact_hessians[9 * row + 3 * j + i]) * Real(0.5);
    }
    for (int entry = offsets[row]; entry < offsets[row + 1]; ++entry) {
        int elem = elements[entry];
        if (material_scale) {
            mu = base_mu * material_scale[2 * elem];
            lambda = base_lambda * material_scale[2 * elem + 1];
        }
        const Real *b = shape_gradients + 3 * entry;
        const Real *current = f + 9 * elem;
        Real vol = volumes[elem];
        Real cof[9], d_j[3], fb[3];
        cofactor(current, cof);
        multiply(cof, b, d_j);
        multiply(current, b, fb);
        Real pressure = lambda * (det(current, cof) - 1) - mu;
        for (int i = 0; i < 3; ++i) g[i] += vol * (mu * fb[i] + pressure * d_j[i]);
        Real diagonal = vol * mu * dot(b, b);
        add_rank_one(h, vol * lambda, d_j);
        if (damping_rate > 0) {
            const Real *old_cof = previous_cof + 9 * elem;
            Real df[9], dfb[3], old_d_j[3], delta_j = 0;
            for (int i = 0; i < 9; ++i) {
                df[i] = current[i] - previous_f[9 * elem + i];
                delta_j += old_cof[i] * df[i];
            }
            multiply(old_cof, b, old_d_j);
            multiply(df, b, dfb);
            for (int i = 0; i < 3; ++i)
                g[i] += vol * damping_rate * (mu * dfb[i] + lambda * delta_j * old_d_j[i]);
            add_rank_one(h, vol * damping_rate * lambda, old_d_j);
            diagonal += diagonal * damping_rate;
        }
        for (int i = 0; i < 3; ++i) h[4 * i] += diagonal;
    }

    Real delta[3];
    solve_local(h, g, relative_floor, delta);
    Real fraction = 1;
    if (min_j > 0) {
        for (int entry = offsets[row]; entry < offsets[row + 1]; ++entry) {
            const Real *current = f + 9 * elements[entry];
            Real cof[9], d_j[3];
            cofactor(current, cof);
            multiply(cof, shape_gradients + 3 * entry, d_j);
            Real j = det(current, cof);
            Real margin = j - fmin(j, min_j);
            Real change = dot(d_j, delta);
            if (change < -margin) fraction = fmin(fraction, Real(0.9) * margin / -change);
        }
    }
    for (int i = 0; i < 3; ++i) {
        delta[i] *= fraction;
        x[3 * vertex + i] += delta[i];
    }
    // Vertices in one color never share a tetrahedron, so these writes are disjoint.
    for (int entry = offsets[row]; entry < offsets[row + 1]; ++entry) {
        Real *current = f + 9 * elements[entry];
        const Real *b = shape_gradients + 3 * entry;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                current[3 * i + j] += delta[i] * b[j];
    }
}
