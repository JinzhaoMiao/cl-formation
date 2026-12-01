"""Distributed TAES nominal policy, robust clearance constraints and learning.

Each agent receives the reference position, velocity, and acceleration. Each QP
has only the host's three input components. Safety neighbors exchange current
allocation reference accelerations before the independent solves. The host's
measured acceleration is used in the subsequent executed-data learning update.
"""
from __future__ import annotations

import numpy as np
from .short_qp_protocol import STOPPING, new_solver
from scipy import sparse
from scipy.optimize import linprog

from .config import ExperimentConfig
from .dynamics import drag_acceleration
from .taes_basis import basis_data, reference_feedforward
from .safety import QPResult, SafetyRecord
from .taes_tracking import tracking_constraint
from .taes_critic import ControllerFailure, CriticIntegrationError, DynamicHistoryCritic, parameters_for_method, method_settings


def local_errors(config, i, positions, velocities, reference_position, reference_velocity):
    zp = positions[i] - reference_position - config.formation_offsets[i]
    zv = velocities[i] - reference_velocity
    return np.r_[zp, zv]


def directional_projection_metric(control_weight, direction_weight, reference_velocity,
                                  velocity_epsilon=1e-3):
    """Smooth positive metric for the experimental G=I; no future signals."""
    if control_weight <= 0 or direction_weight < 0 or velocity_epsilon <= 0:
        raise ValueError('Projection weights must be positive, with nonnegative direction weight')
    velocity = np.asarray(reference_velocity, dtype=float)
    direction = velocity/np.sqrt(float(velocity@velocity)+velocity_epsilon**2)
    return control_weight*(np.eye(3)+direction_weight*np.outer(direction, direction))


class TAESController:
    def __init__(self, config: ExperimentConfig, initial_weights: np.ndarray,
                 method: str = "proposed", disturbance_scale: float = 1.0):
        self.config = config
        self.method = method
        self.parameters = parameters_for_method(method)
        expected_size = 5 if self.parameters.feedforward_basis else 3
        if np.shape(initial_weights) != (config.n_agents, expected_size):
            raise ValueError(f"TAES {method} requires {expected_size} weights per agent")
        self.omega_bound = abs(float(disturbance_scale)) * config.disturbance_bound
        self.critics = [DynamicHistoryCritic(config, w, self.parameters) for w in initial_weights]
        self.memberships = [None] * config.n_agents
        self.set_events = []
        self.fe_events = []
        self.last_data = {}
        self.last_rows = []
        self.last_rhs = []
        self.last_min_slack = np.inf
        self.last_min_chi = np.inf
        self.activation_violations = 0
        self.last_safety_neighbors = []
        self.last_weights = initial_weights.copy()
        self.initial_weights = initial_weights.copy()

    def _neighbors(self, positions):
        return [
            {j for j in range(self.config.n_agents) if i != j and
             np.linalg.norm(positions[i]-positions[j]) <= self.config.pair_detection_distance}
            for i in range(self.config.n_agents)
        ]

    def _record(self, key, kind, i, j, distance, radius, rate):
        # Preserve the shared record layout using physical squared clearance.
        h = distance**2 - radius**2
        return SafetyRecord(key, kind, i, j, h, 0.0,
                            h, 2*distance*rate+self.parameters.safety_alpha1*h,
                            distance, radius)

    def value_basis(self, z, agent):
        """Default quadratic value features; research variants may override."""
        return basis_data(z)

    def nominal_policy(self, gradient_velocity, agent):
        """Value-gradient policy; experimental subclasses may extend the actor."""
        return -gradient_velocity/(2*self.config.control_weight)

    def obstacle_acceleration_upper_bound(self, obstacle, time, agent, normal, prior_bound):
        """Original robust bound; experiments may supply a certified directional bound."""
        return prior_bound

    def prepare_control_problem(self, time, dt, positions, velocities, reference_position,
                reference_velocity, obstacles, active_obstacles, previous_control,
                *, reference_acceleration=None, reference_jerk=None):
        c, p = self.config, self.parameters
        neighbors = self._neighbors(positions)
        changed = np.zeros(c.n_agents, dtype=bool)
        for i in range(c.n_agents):
            membership = (tuple(sorted(active_obstacles[i])), tuple(sorted(neighbors[i])))
            if membership != self.memberships[i]:
                initial = self.memberships[i] is None
                old = ((), ()) if initial else self.memberships[i]
                self.set_events.append({
                    "time": float(time), "agent": i+1,
                    "event": "initial" if initial else "update",
                    "obstacles": list(membership[0]), "safety_neighbors": list(membership[1]),
                    "weights_retained": True,
                })
                for l in set(membership[0]) - set(old[0]):
                    center, speed, _ = obstacles[l].kinematics(time)
                    q, w = positions[i]-center, velocities[i]-speed
                    d = float(np.linalg.norm(q))
                    g = d-c.agent_radius-obstacles[l].radius
                    chi = float(q @ w)/max(d, 1e-15)+p.safety_alpha1*g
                    self.activation_violations += int(g <= 0 or chi < -1e-8)
                for j in set(membership[1]) - set(old[1]):
                    q, w = positions[i]-positions[j], velocities[i]-velocities[j]
                    d = float(np.linalg.norm(q))
                    g = d-2*c.agent_radius
                    chi = float(q @ w)/max(d, 1e-15)+p.safety_alpha1*g
                    self.activation_violations += int(g <= 0 or chi < -1e-8)
                self.memberships[i] = membership
                changed[i] = True

        weights = np.vstack([critic.weights for critic in self.critics])
        self.last_weights = weights.copy()
        z = np.array([local_errors(c, i, positions, velocities, reference_position,
                                   reference_velocity) for i in range(c.n_agents)])
        self.z = z
        self.last_safety_neighbors = neighbors
        if p.feedforward_basis:
            if reference_acceleration is None or reference_jerk is None:
                raise ValueError("The feedforward basis needs reference acceleration and jerk")
            self.feedforward_reference, nu, nu_rate = reference_feedforward(
                c, reference_velocity, reference_acceleration, reference_jerk)
            self.reference_nu, self.reference_nu_rate = nu, nu_rate
            self.basis_data = [basis_data(z[i], nu[i], nu_rate[i]) for i in range(c.n_agents)]
        else:
            self.basis_data = [self.value_basis(z[i], i) for i in range(c.n_agents)]
        nominal = np.zeros((c.n_agents, 3))
        for i in range(c.n_agents):
            # zdot_i = v_i - v_0 has the identity derivative with respect to v_i.
            grad_v = self.basis_data[i][1][:, 3:].T @ weights[i] / p.basis_scale
            nominal[i] = self.nominal_policy(grad_v, i)
        drift = drag_acceleration(velocities, c.drag)
        input_lower = np.maximum(-c.input_limit, previous_control-c.control_rate_limit*dt)
        input_upper = np.minimum(c.input_limit, previous_control+c.control_rate_limit*dt)
        allocation_reference = (np.clip(nominal, input_lower, input_upper)
                                if p.bounded_allocation_reference else nominal)
        self.allocation_reference = allocation_reference.copy()
        nominal_acceleration = drift + allocation_reference
        rows = [[] for _ in range(c.n_agents)]
        rhs = [[] for _ in range(c.n_agents)]
        records, chis = [], []
        alpha_sum = p.safety_alpha1+p.safety_alpha2
        alpha_product = p.safety_alpha1*p.safety_alpha2
        for i in range(c.n_agents):
            for l in sorted(active_obstacles[i]):
                obstacle = obstacles[l]
                center, speed, _ = obstacle.kinematics(time)
                q, w = positions[i]-center, velocities[i]-speed
                distance = float(np.linalg.norm(q))
                if distance <= 0:
                    raise ControllerFailure(f"Agent {i+1} coincides with obstacle {obstacle.name} at t={time:.6f}", {
                        "failure_phase": "safe_domain_exit", "control_time_s": float(time),
                        "agent": i+1, "obstacle": obstacle.name,
                    })
                normal = q/distance
                rate = float(normal @ w)
                radius = c.agent_radius + obstacle.radius
                gap = distance-radius
                curvature = (float(w @ w)-rate**2)/distance
                moving = obstacle.direction is not None and np.linalg.norm(obstacle.direction) > 0
                acceleration_bound = (abs(obstacle.amplitude)*obstacle.omega**2 if moving else 0.0)
                acceleration_bound += c.obstacle_acceleration_uncertainty
                acceleration_bound = self.obstacle_acceleration_upper_bound(
                    obstacle, time, i, normal, acceleration_bound)
                bound = (self.omega_bound+acceleration_bound-float(normal @ drift[i])
                         -curvature-alpha_sum*rate-alpha_product*gap)
                rows[i].append(normal)
                rhs[i].append(bound)
                records.append(self._record(f"A{i+1}-{obstacle.name}", "obstacle", i, -1,
                                            distance, radius, rate))
                chis.append(rate+p.safety_alpha1*(distance-radius))
            for j in sorted(neighbors[i]):
                if j <= i:
                    continue
                q, w = positions[i]-positions[j], velocities[i]-velocities[j]
                distance = float(np.linalg.norm(q))
                if distance <= 0:
                    raise ControllerFailure(f"Agents {i+1} and {j+1} coincide at t={time:.6f}", {
                        "failure_phase": "safe_domain_exit", "control_time_s": float(time),
                        "agent": i+1, "other_agent": j+1,
                    })
                normal = q/distance
                rate = float(normal @ w)
                gap = distance-2*c.agent_radius
                curvature = (float(w @ w)-rate**2)/distance
                rows[i].append(normal)
                rows[j].append(-normal)
                if p.nominal_pair_allocation:
                    deficit = (2*self.omega_bound-float(normal @ (nominal_acceleration[i]-nominal_acceleration[j]))
                               -curvature-alpha_sum*rate-alpha_product*gap)
                    rhs[i].append(0.5*deficit+float(normal @ allocation_reference[i]))
                    rhs[j].append(0.5*deficit-float(normal @ allocation_reference[j]))
                else:
                    # Each host uses only its own drift and the shared relative motion.
                    half_requirement = self.omega_bound-0.5*(curvature+alpha_sum*rate+alpha_product*gap)
                    rhs[i].append(half_requirement-float(normal @ drift[i]))
                    rhs[j].append(half_requirement+float(normal @ drift[j]))
                records.append(self._record(f"A{i+1}-A{j+1}", "agent", i, j,
                                            distance, 2*c.agent_radius, rate))
                chis.append(rate+p.safety_alpha1*(distance-2*c.agent_radius))

        if not p.safety_constraints:
            rows = [[] for _ in range(c.n_agents)]
            rhs = [[] for _ in range(c.n_agents)]
            records = []
        self.tracking_values = np.zeros(c.n_agents)
        self.tracking_drift_bounds = np.zeros(c.n_agents)
        self.tracking_rows = np.zeros((c.n_agents, 3))
        self.tracking_rhs = np.zeros(c.n_agents)
        if p.tracking_certificate:
            if reference_acceleration is None:
                raise ValueError("The tracking certificate requires reference acceleration")
            for i in range(c.n_agents):
                row, bound, value, drift_bound = tracking_constraint(
                    z[i], drift[i], np.asarray(reference_acceleration), self.omega_bound,
                    p.tracking_decay_rate, p.tracking_residual)
                rows[i].append(row)
                rhs[i].append(bound)
                self.tracking_rows[i], self.tracking_rhs[i] = row, bound
                self.tracking_values[i], self.tracking_drift_bounds[i] = value, drift_bound
        if p.projection_direction_weight > 0:
            metric = directional_projection_metric(c.control_weight,
                p.projection_direction_weight, reference_velocity, p.projection_velocity_epsilon)
        else:
            metric = c.control_weight*np.eye(3)
        self.projection_metric = metric
        self.last_rows = [np.asarray(row, dtype=float).reshape(-1, 3) for row in rows]
        self.last_rhs = [np.asarray(bound, dtype=float) for bound in rhs]
        self.last_min_chi = min(chis, default=np.inf)
        return nominal, input_lower, input_upper, tuple(records), changed

    def control(self, time, dt, positions, velocities, reference_position,
                reference_velocity, obstacles, active_obstacles, previous_control,
                *, reference_acceleration=None, reference_jerk=None):
        nominal, input_lower, input_upper, records, changed = self.prepare_control_problem(
            time, dt, positions, velocities, reference_position, reference_velocity,
            obstacles, active_obstacles, previous_control,
            reference_acceleration=reference_acceleration, reference_jerk=reference_jerk)
        c, p = self.config, self.parameters
        neighbors, metric = self.last_safety_neighbors, self.projection_metric
        applied = np.zeros_like(nominal)
        iterations, objective, all_slacks = 0, 0.0, []
        for i in range(c.n_agents):
            A, b = self.last_rows[i], self.last_rhs[i]
            lower = input_lower[i]
            upper = input_upper[i]
            tolerance = 5*c.qp_eps_abs + c.qp_eps_rel*max(1.0, float(np.max(abs(b), initial=0)))

            def fail_safety(message, feasibility=None):
                if feasibility is None:
                    feasibility = linprog(np.r_[np.zeros(3), 1.0],
                        A_ub=np.column_stack((-A, -np.ones(len(b)))), b_ub=-b,
                        bounds=list(zip(lower, upper))+[(0, None)], method="highs")
                raise ControllerFailure(message, {
                    "failure_phase": "local_safety", "control_time_s": float(time),
                    "agent": i+1, "method": self.method, "A": A.tolist(), "b": b.tolist(),
                    "input_lower": lower.tolist(), "input_upper": upper.tolist(),
                    "nominal_inputs": nominal.tolist(), "previous_input": previous_control[i].tolist(),
                    "feasibility_lp_success": bool(feasibility.success),
                    "minimum_uniform_safety_slack": float(feasibility.fun) if feasibility.success else None,
                    "minimum_slack_input": feasibility.x[:3].tolist() if feasibility.success else None,
                    "feasibility_tolerance": float(tolerance),
                    "active_obstacle_indices": [sorted(items) for items in active_obstacles],
                    "safety_neighbors": [sorted(items) for items in neighbors],
                    "last_critic_diagnostics": [critic.last_diagnostics for critic in self.critics],
                })

            nominal_feasible = (np.all(A @ nominal[i] >= b) and
                                np.all(nominal[i] >= lower) and np.all(nominal[i] <= upper))
            if changed[i] and not nominal_feasible and len(b):
                feasibility = linprog(np.r_[np.zeros(3), 1.0],
                    A_ub=np.column_stack((-A, -np.ones(len(b)))), b_ub=-b,
                    bounds=list(zip(lower, upper))+[(0, None)], method="highs")
                if not feasibility.success or feasibility.fun > tolerance:
                    slack = None if not feasibility.success else float(feasibility.fun)
                    fail_safety(f"TAES local safety feasibility failed at t={time:.6f}, agent={i+1}, minimum_slack={slack}", feasibility)
            if nominal_feasible:
                applied[i] = nominal[i]
            else:
                solver = new_solver()
                quadratic = (sparse.csc_matrix(metric) if p.projection_direction_weight > 0
                             else sparse.eye(3, format="csc")*c.control_weight)
                linear = (-metric@nominal[i] if p.projection_direction_weight > 0
                          else -c.control_weight*nominal[i])
                solver.setup(P=quadratic,
                    q=linear, A=sparse.csc_matrix(np.vstack((A, np.eye(3)))),
                    l=np.r_[b, lower], u=np.r_[np.full(len(b), np.inf), upper],
                    verbose=False, polishing=False, max_iter=c.qp_max_iter, **STOPPING)
                solution = solver.solve(raise_error=False)
                if solution.x is None or solution.info.status_val not in (1, 2):
                    fail_safety(f"TAES local safety QP failed at t={time:.6f}, agent={i+1}: {solution.info.status}")
                applied[i] = np.clip(solution.x, lower, upper)
                iterations += solution.info.iter
                if np.any(A @ applied[i] < b-tolerance):
                    fail_safety(f"TAES local safety residual exceeds tolerance at t={time:.6f}, agent={i+1}")
            all_slacks.extend((A @ applied[i]-b).tolist())
            if p.projection_direction_weight > 0:
                correction = applied[i]-nominal[i]
                objective += .5*float(correction@metric@correction)
            else:
                objective += 0.5*c.control_weight*float(np.sum((applied[i]-nominal[i])**2))
        self.tracking_slacks = np.einsum("ij,ij->i", self.tracking_rows, applied)-self.tracking_rhs
        self.last_min_slack = min(all_slacks, default=np.inf)
        return nominal, QPResult(applied, np.zeros(c.n_agents), "solved", int(iterations),
                                 objective, tuple(records), np.zeros(c.n_agents), np.zeros(c.n_agents))

    def residual_weight(self, i, time, positions, obstacles, active_obstacles):
        c, p = self.config, self.parameters
        gaps = [float(np.linalg.norm(positions[i]-positions[j]))-2*c.agent_radius
                for j in sorted(self.last_safety_neighbors[i])]
        for l in sorted(active_obstacles[i]):
            center, _, _ = obstacles[l].kinematics(time)
            gaps.append(float(np.linalg.norm(positions[i]-center))-(c.agent_radius+obstacles[l].radius))
        g = min(gaps, default=np.inf)
        if g <= 0:
            raise ControllerFailure(f"TAES safe analysis domain lost at t={time:.6f}, agent={i+1}", {
                "failure_phase": "safe_domain_exit", "control_time_s": float(time),
                "agent": i+1, "method": self.method, "local_clearance_m": float(g),
                "physical_overlap_observed": bool(g < 0),
            })
        if p.residual_weighting and np.isfinite(g):
            return 1.0/(1.0+p.residual_varpi/g**p.residual_power)
        return 1.0

    def learn(self, time, dt, positions, velocities, reference_acceleration,
              applied_control, measured_acceleration, obstacles, active_obstacles):
        c, p = self.config, self.parameters
        drift = drag_acceleration(velocities, c.drag)
        physical_disturbance = measured_acceleration-drift-applied_control
        if np.max(np.linalg.norm(physical_disturbance, axis=1)) > self.omega_bound+1e-8:
            raise RuntimeError("Measured physical disturbance exceeds the declared TAES ball")
        sigma_all, eta_all, varphi_all = [], [], []
        for i, critic in enumerate(self.critics):
            acceleration_error = measured_acceleration[i]-reference_acceleration
            z = self.z[i]
            values, jacobian, time_rate = self.basis_data[i]
            sigma = (jacobian @ np.r_[z[3:], acceleration_error]+time_rate
                     -c.discount_rate*values)/p.basis_scale
            varphi = self.residual_weight(i, time, positions, obstacles, active_obstacles)
            eta = (c.critic_q_position*float(z[:3] @ z[:3])
                   +c.critic_q_velocity*float(z[3:] @ z[3:])
                   +c.control_weight*float(applied_control[i] @ applied_control[i]))
            if p.disturbance_penalty:
                eta -= c.game_gamma**2*float(physical_disturbance[i] @ physical_disturbance[i])
            was_detected = critic.detected
            if dt > 0:
                try:
                    critic.update(time, dt, sigma, eta, varphi)
                except CriticIntegrationError as exc:
                    exc.diagnostics.update({
                        "agent": i+1, "method": self.method,
                        "local_error": z.tolist(),
                        "nominal_input": (-self.config.control_weight**-1/2 *
                            jacobian[:, 3:].T @ self.last_weights[i] /
                            p.basis_scale).tolist(),
                        "applied_input": applied_control[i].tolist(),
                        "local_set_events": self.set_events,
                    })
                    raise
            else:
                critic.last_substeps = 0
            if critic.detected and not was_detected:
                self.fe_events.append({"agent": i+1, "time": float(critic.detection_time)})
            sigma_all.append(sigma)
            eta_all.append(eta)
            varphi_all.append(varphi)
        self.last_data = {
            "sigma": np.asarray(sigma_all), "eta": np.asarray(eta_all),
            "varphi": np.asarray(varphi_all),
            "physical_disturbance": physical_disturbance,
        }

    def metadata(self):
        return {**method_settings(self.config, self.method),
                "actual_initial_weights": self.initial_weights.tolist()}
