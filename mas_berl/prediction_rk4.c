/* Nine-state RK4 for the manuscript's 3-D drag model and running costs.
   Python supplies the same reference samples and initial safety projections. */
extern double sqrt(double);

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

enum { DIM = 3, STATE = 9, REF = 8, OBSTACLE = 7 };

static int derivative(const double state[STATE], const double *weight, const double *first,
                       const double *ref, const double *objects, int count, int holding,
                       const double *params, double result[STATE]) {
    const double drag = params[0], denominator = params[1], limit = params[2];
    const double speed = sqrt(state[3]*state[3] + state[4]*state[4] + state[5]*state[5]);
    double position_cost = 0, velocity_cost = 0, effort = 0, overlap = 0;
    for (int d = 0; d < DIM; ++d) {
        double ep = state[d] - ref[1+d], ev = state[3+d] - ref[4+d];
        double u = first[d];
        if (!holding) {
            u = -(weight[1]*ep + weight[2]*ev) / denominator;
            if (!__builtin_isfinite(u)) return 0;
            if (u < -limit) u = -limit;
            if (u > limit) u = limit;
        }
        result[d] = state[3+d];
        result[3+d] = -drag*speed*state[3+d] + u;
        position_cost += ep*ep;
        velocity_cost += ev*ev;
        effort += u*u;
    }
    for (int j = 0; j < count; ++j) {
        const double *obj = objects + OBSTACLE*j;
        double distance2 = 0;
        for (int d = 0; d < DIM; ++d) {
            double delta = (state[d]-obj[d]) - ref[0]*obj[3+d];
            distance2 += delta*delta;
        }
        double gap = obj[6]-distance2;
        if (!__builtin_isfinite(gap) || !(obj[6] > 0)) return 0;
        if (gap > 0) overlap += gap*gap/(4*obj[6]);
    }
    result[6] = ref[7]*(params[3]*position_cost + params[4]*velocity_cost);
    result[7] = ref[7]*params[5]*effort;
    result[8] = overlap;
    return 1;
}

EXPORT int prediction_rk4(double *states, const double *weights, const double *first,
                          int candidates, const double *refs, int steps, const double *objects,
                          int count, const double *params, double step, double hold_time) {
    for (int i = 0; i < candidates; ++i) {
        double *state = states + STATE*i;
        for (int k = 0; k < steps; ++k) {
            const double *ref = refs + 3*REF*k;
            int holding = ref[0] < hold_time - 1e-9;
            double stages[4][STATE], trial[STATE];
            const double *stage_state = state;
            for (int s = 0; s < 4; ++s) {
                int node = (s == 0) ? 0 : (s == 3 ? 2 : 1);
                if (!derivative(stage_state, weights+DIM*i, first+DIM*i, ref+REF*node,
                                objects, count, holding, params, stages[s])) return 0;
                if (s < 3) {
                    for (int d = 0; d < STATE; ++d)
                        trial[d] = state[d] + step*stages[s][d]/(s == 2 ? 1.0 : 2.0);
                    stage_state = trial;
                }
            }
            for (int d = 0; d < STATE; ++d) {
                state[d] += step*(stages[0][d] + 2*stages[1][d] + 2*stages[2][d] + stages[3][d])/6;
                if (!__builtin_isfinite(state[d])) return 0;
            }
        }
    }
    return 1;
}
