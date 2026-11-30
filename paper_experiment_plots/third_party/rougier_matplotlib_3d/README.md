# Rougier matplotlib-3d adaptation

Sources (retrieved 2026-09-13):
- https://github.com/rougier/matplotlib-3d/blob/master/spheres.py
- https://github.com/rougier/matplotlib-3d/blob/master/mpl3d/glm.py
- https://github.com/rougier/matplotlib-3d/blob/master/mpl3d/mesh.py
- https://matplotlib.org/matplotblog/posts/custom-3d-engine/

BSD-2-Clause; see LICENSE.txt. geometry.py retains sphere tessellation,
normalization, face lighting and homogeneous transformation functions.
Imports were reduced to NumPy and the default clipping bounds made explicit.
The example entry points and interactive display code are omitted.

The projected trajectory panel in templates/measurement_panels.py adapts the
mesh example's projection and depth sorting to ordinary vector Matplotlib
collections. Camera framing, scientific axes, saved-data geometry and
trajectory visibility are specific to this paper. All fonts, sizes and agent
colors continue to come from paper_experiment_plots.common. There is no
external simulator, installed rendering backend, or bitmap scene layer.
