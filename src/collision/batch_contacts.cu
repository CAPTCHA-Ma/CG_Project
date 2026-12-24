// One thread per global vertex. Ground response uses the viewer's float state;
// the sphere snapshot, offsets and CSR reduction use double precision.
extern "C" __global__ void contacts(
    int count, const int *vertices, const float *x, const float *previous,
    const double *shift, const double *old_proxy, const double *predicted,
    const int *indptr, const int *own, const int *other, const int *proxy_vertex,
    const double *radius, const double *weight, double dt, double k, double mu,
    double eps, float ground_k, float ground_mu, float ground_eps,
    float *force, float *hessian, long long *active
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    int i = vertices[row];
    float *f = force + 3*row;
    float *h = hessian + 9*row;
    for (int a = 0; a < 3; ++a) f[a] = 0;
    for (int a = 0; a < 9; ++a) h[a] = 0;
    if (x[3*i+1] < 0) {
        f[1] = -ground_k * x[3*i+1];
        h[4] = ground_k;
        float vx = (x[3*i] - previous[3*i]) / float(dt);
        float vz = (x[3*i+2] - previous[3*i+2]) / float(dt);
        float speed = hypotf(vx, vz), denom = speed + ground_eps;
        float scale = ground_mu * f[1];
        f[0] = -scale * (vx / denom);
        f[2] = -scale * (vz / denom);
        float s = (scale / denom) / float(dt);
        float radial = speed > 1e-12f ? speed / denom : 0;
        float nx = radial ? vx / speed : 0, nz = radial ? vz / speed : 0;
        h[0] = s * (1 - radial * nx * nx);
        h[8] = s * (1 - radial * nz * nz);
        h[2] = h[6] = -s * radial * nx * nz;
    }
    double sf[3] = {}, sh[9] = {};
    long long hits = 0;
    for (int t = indptr[i]; t < indptr[i+1]; ++t) {
        int p = own[t], q = other[t], j = proxy_vertex[q];
        double n[3], v[3], d2 = 0;
        for (int a = 0; a < 3; ++a) {
            double u = x[3*i+a] + shift[3*i+a];
            // Never read another body's live position within a color.
            double w = predicted[3*q+a];
            n[a] = u - w;
            d2 += n[a]*n[a];
            v[a] = ((u-old_proxy[3*i+a]) - (w-old_proxy[3*j+a])) / dt;
        }
        double d = sqrt(d2), depth = radius[p] + radius[q] - d;
        if (depth <= 0) continue;
        ++hits;
        double dot = 0, speed2 = 0;
        for (int a = 0; a < 3; ++a) {
            n[a] = d > 1e-12 ? n[a]/d : (a == 0 ? (i < j ? 1. : -1.) : 0.);
            dot += v[a]*n[a];
        }
        for (int a = 0; a < 3; ++a) {
            v[a] -= dot*n[a];
            speed2 += v[a]*v[a];
        }
        double speed = sqrt(speed2), denom = speed + eps;
        double load = k * depth, scale = mu * load / denom;
        double weight_pair = sqrt(weight[p]*weight[q]);
        for (int a = 0; a < 3; ++a) {
            sf[a] += weight_pair * (load*n[a] - scale*v[a]);
            for (int b = 0; b < 3; ++b) {
                double nn = n[a]*n[b];
                double slip = speed > 1e-12 ? v[a]*v[b]/(speed*denom) : 0;
                sh[3*a+b] += weight_pair * (k*nn + scale/dt * ((a==b)-nn-slip));
            }
        }
    }
    for (int a = 0; a < 3; ++a) f[a] += float(sf[a]);
    for (int a = 0; a < 9; ++a) h[a] += float(sh[a]);
    if (active) active[row] = hits;
}
