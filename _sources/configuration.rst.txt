Model configuration
===================

Start with the :doc:`model guide <models/index>` to choose a class. The
:doc:`quickstart` gives a working constructor. All indices below start at zero.

Observations and outputs
------------------------

- Use a two-dimensional batch with shape ``(n_samples, input_dim)``.
  Represent one observation as ``(1, input_dim)`` and a single feature as
  ``(n_samples, 1)``. Use float32 for numerical inputs and gradients.
- With ``tensor=True``, the default, predictions are PyTorch tensors.
  For NumPy inference use ``model(x, requires_grad=False, tensor=False)``.
  For scalar regression, reshape predictions to the target shape before
  subtraction. Combining a vector with a column can produce a square matrix.
- To predict with just the first three trees, use ``start_idx=0, stop_idx=3``
  in the model call. A prediction stop index of zero or None uses the
  remaining trees. Optimizer indices instead refer to output columns.

Tree structure
--------------

Pass these keys in ``tree_struct``.

.. list-table::
   :header-rows: 1

   * - Key
     - Effect
   * - ``grow_policy``
     - Greedy trees choose a split per node. Oblivious trees share the
       split across all nodes at a depth. Use ``"greedy"`` or ``"oblivious"``.
   * - ``max_depth``
     - Integer from 0 to 30, default 4. Start small, as the number of
       possible leaves doubles at each level.
   * - ``n_bins``
     - Number of candidates per numerical feature.
   * - ``min_data_in_leaf``
     - Minimum number of training samples in a leaf.
   * - ``par_th``
     - Sample threshold for CPU parallelism.

Optimizers and schedules
------------------------

Set ``algo`` to ``"SGD"`` or ``"Adam"`` and choose a positive ``lr``.
Each optimizer covers the half-open range ``[start_idx, stop_idx)``.
Ranges cannot overlap. For a shared actor with two logits, a reward critic
and a cost critic, use ranges ``[0, 2)``, ``[2, 3)`` and ``[3, 4)``.
Separate ensembles number their own outputs from zero.

The default constant schedule uses the same rate for every tree.
For ``scheduler="Linear"``, set a positive final rate ``stop_lr`` and an
integer ``T >= 1``. The rate for zero-based tree index ``t`` is
``lr + min(t / T, 1) * (stop_lr - lr)``. With ``T=1`` only the first
tree uses the initial rate. Both decreasing and increasing schedules work.
See :doc:`features` for hardware limits.

Split scoring and feature weights
---------------------------------

The ``params`` dictionary controls the following options.

- ``split_score_func`` selects ``"Cosine"`` (default) or ``"L2"``.
- ``generator_type`` selects ``"Quantile"`` (default) or ``"Uniform"``
  for candidate thresholds.
- ``feature_weights`` assigns nonnegative multipliers to split scores in
  original input-column order. The default weight is one.
- ``control_variates=True`` enables gradient variance reduction for
  single-objective training on CPU.
- For ``n_objs``, ``lambda_objs`` and ``lambda_penalty``, see :doc:`split_rl`.
- ``validate_obj_labels`` checks that each guidance label is an integer
  from 0 through ``n_objs - 1``. Value checks default to on for CPU and off
  for CUDA to avoid synchronizing every update. Enable them when debugging
  GPU inputs. GBRL always checks the label vector's shape.

Monotonic constraints
---------------------

Set ``params["monotonic_constraints"]`` to a mapping from numeric feature
indices to pairs of direction and output indices. For example,
``{0: ("increasing", 0), 1: ("decreasing", [0, 1])}`` specifies two
constraints. Directions also accept ``"+"``, ``1``, ``"-"`` and ``-1``.

Use oblivious trees and SGD for every optimizer. Actor-critic constraints
apply to policy outputs. Multi-objective constraints apply to objective 0.
MultiGBTLearner, including separate actor-critic ensembles, does not
support constraints. Compression and distillation are unavailable for
constrained models.

During scoring, GBRL pools child means that would violate the required
ordering. After fitting, it projects the leaf values onto the set of
monotone values using Dykstra's cyclic projections. If the iteration limit
is reached, a cleanup pass enforces the ordering and GBRL warns that the
projection may be approximate. See the :doc:`worked example <examples>`.

Working with trained ensembles
------------------------------

Use ``get_num_trees()`` to check ensemble size, ``get_device()`` to check
placement and ``set_device("cuda")`` to move a compatible model. Requesting
unavailable CUDA or moving Adam to CUDA raises an error. See
:doc:`examples` for checkpoints, SHAP, tree transfer and export.

Compression is experimental. Distillation attaches a student model, which
restricts operations including ranged prediction, SHAP, saving and export.
Keep an unmodified checkpoint if you need these operations later.
