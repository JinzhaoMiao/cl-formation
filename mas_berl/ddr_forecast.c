/* DDR-MPC's original zero-order-hold propagation and finite-horizon
   quadratic objective. The optimizer, risk margins and constraints stay in Python. */
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT void ddr_motion(int agents, int h, double dt, const double *p, const double *v,
                       const double *drift, const double *plans, double *out) {
    double half_dt2 = 0.5 * (dt * dt);
    for (int i = 0; i < agents; ++i)
        for (int d = 0; d < 3; ++d) {
            double x = p[3*i+d], speed = v[3*i+d];
            for (int k = 0; k < h; ++k) {
                int t = i*h+k;
                double a = drift[3*i+d] + plans[3*t+d];
                x = x + dt*speed + half_dt2*a;
                speed += dt*a;
                out[6*t+d] = x;
                out[6*t+3+d] = speed;
            }
        }
}

EXPORT void ddr_cost(int terms, int dim, const double *maps, const double *offsets,
                     const double *weights, double *hessian, double *linear) {
    for (int t = 0; t < terms; ++t) {
        const double *x = maps + t*3*dim, *y = x+dim, *z = y+dim;
        const double *offset = offsets + 3*t;
        double scale = 2.0 * weights[t];
        for (int i = 0; i < dim; ++i) {
            linear[i] += scale * (x[i]*offset[0] + y[i]*offset[1] + z[i]*offset[2]);
            for (int j = 0; j < dim; ++j)
                hessian[i*dim+j] += scale * (x[i]*x[j] + y[i]*y[j] + z[i]*z[j]);
        }
    }
}
