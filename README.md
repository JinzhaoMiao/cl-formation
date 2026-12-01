# CL Formation

Simulation code for learning-based formation tracking in multiagent systems.

## Installation

Use Python 3.12 and run the following commands from this directory.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# On Linux or macOS, activate with: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The recorded simulations used Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1 and OSQP 1.1.3 on Windows with an Intel Core i5-11400. The figures use pandas and Matplotlib. Install a TeX distribution providing `latex`, `kpsewhich`, `dvipng`, the Times and AMS packages, and make Poppler’s `pdftoppm` available on PATH. These external programs are needed only for plotting. For new simulations install a C99 compiler compatible with Clang or GCC. The recorded runs used Clang 22.1.4.

## Tables and figures from a completed run

The full-suite commands below generate the measurements. With their default example paths, `python -m Postprocessing.tables` reads `trials.csv` and `mission_timing.csv` from `results/new-performance/`. It writes Tables II and III and the paired differences to `results/tables/`. To rebuild the timing summary from saved trials, run `python -m Postprocessing.mission_timing results/new-performance`. The command `python -m paper_experiment_plots.plot_figures` reads the nominal trial 1 trajectories from `results/new-performance/` and the team timing files from `results/new-team/`. Each figure is exported as a vector PDF and SVG, a PNG preview and a CSV of plotted values in `results/figures/`. Use `--figure 6` to redraw only Figure 6.

**Table II.** Each method has 30 paired trial indices under each of three disturbances. Seed-level means require a complete triplet with the metric available. Tracking settling times extend through 230 s. Weight stabilization times apply to the learning methods and range from 0.02 to 235 s. A reported policy stabilization time requires an accepted policy update. The two dispersion columns use the sample standard deviation across eligible seeds. Clearance and separation are the minima over completed missions. The CSV provides completion counts and the number of eligible seeds for each mean. Paired differences use the same eligible seeds on both sides. For the proposed method and each ablation, `trials.csv` stores the effective learning and controller settings in `learning_configuration`, together with `history`, `projection_direction_weight` and `prediction_parameters`. Before writing trial metrics, the suite verifies both seeds, the method settings and the agreement between completion status and failure details.

**Table III.** Each of the four methods contributes 1,080,000 complete control cycles. Each cycle covers the sequential computation for the whole team. The mean, 95th percentile and observed maximum are calculated from pooled cycles. The percentile is computed on the individual cycle measurements. The terminal observation at 240 s contributes no additional cycle. Wall-clock measurements depend on hardware and system load. Rows may appear in any order in a per-method archive. Each condition and trial pair must occur exactly once, with its cycle measurements on the same row. Each per-method archive supplied to `--cycle-data` must contain the scalar string `cycle_timing_end="before_state_lifting"`. The generated `mission_timing.csv` carries the same verified learning settings as `trials.csv` for the proposed method. In an external `full.npz`, `history` and `projection_direction_weight` are scalars, and `prediction_parameters` and `learning_configuration` are JSON strings. The importer checks declared settings against the method and mission protocol and reports missing learning settings for the proposed method.

**Figure 6.** At each of the five team sizes (4, 6, 8, 10 and 12), the three disturbance conditions use trial indices 1, 2 and 3. Every team size uses the same condition–seed pairs. With `--performance-runs`, the nine four-agent records come from the same full-method runs as Table III. Reuse requires a completed trial with matching recorded drag coefficients, disturbance bound and correlation time, and input amplitude and rate limits. Each bar aggregates 108,000 cycles and each marker gives the largest individual cycle time for that size.

## Run the controllers

```sh
python -m mas_berl.build_kernels
python run_case.py --method full --condition nominal --trial 1 --duration 1 --output results/smoke
python -m unittest discover -s tests -v
```

Use `python -m mas_berl.build_kernels --cc PATH_TO_COMPILER` for a compiler outside PATH. Each case needs a new output directory. The one-second example saves 51 sample times in `timeseries.npz` and a `record.json` describing the settings and completion status. Omitting `--duration` requests 240 s by default or 16 s with `--timing`. Available methods and conditions are listed by `python run_case.py --help`. Use `no_history` and `no_directional_metric` for the two ablations. For a larger team, for example, use `--method full --agents 8 --trial 3`.

All methods use the same second-order plant and prescribed course. The plant integration step is 0.02 s. The proposed method and both ablations use the same compiled RK4 predictor with a 0.04 s step over 1.2 s. The initial input hold (`prediction_hold_time`) and the policy review period (`policy_period`) are each 0.2 s. DDR-MPC uses compiled forecast propagation and quadratic cost assembly. OSQP absolute and relative tolerances are 1e−5, with termination checked every 10 iterations. For trial index k, the scenario seed is 20390100 + k and the disturbance seed is 20490100 + k. The plant, disturbance, controller and learning settings are in `config/`.

## Run the full suites

```sh
python run_suite.py table-II --output results/new-performance
python run_suite.py team-timing --performance-runs results/new-performance --output results/new-team
python -m paper_experiment_plots.plot_figures --representative-runs results/new-performance --team-runs results/new-team --output results/new-figures
```

These commands are computationally intensive. The first runs 540 cases sequentially and writes Table II, the paired differences and a detailed `mission_timing.csv` with completion and failure counts. It writes Table III when all four comparison methods have 90 complete runs each. The second command reuses nine four-agent timing records from the main experiment and runs the remaining 36 Figure 6 cases. Without `--performance-runs` it runs all 45 cases. Each case runs in a fresh process with one numerical-library thread. For all four methods, cycle timing includes controller evaluation and any learning updates. The timer stops before state lifting, plant integration, and file writes.

## Sources and reuse

The public entry points select the methods reported in the manuscript. The literature controllers implement adaptations to the common plant.

The authors release their code and accompanying documentation under the [MIT License](LICENSE). The figure code includes geometry adapted from Nicolas P. Rougier's *matplotlib-3d*. Its [attribution](paper_experiment_plots/third_party/rougier_matplotlib_3d/README.md) and [BSD 2-Clause license](paper_experiment_plots/third_party/rougier_matplotlib_3d/LICENSE.txt) accompany that module.
