Split-RL
========

In multi-objective reinforcement learning, two goals can clash in
just a few states. Take a robot that needs to cross a river quickly
and keep its cargo safe. When it’s empty, only speed matters.

The gradients can tell us when the goals clash. They can’t tell us
which one matters more. Often we already know that from a rule, a
sensor or experience. Split-RL lets us use that knowledge during
training.

We’ll use a **toy problem with just eight states** to show how
gradients can cancel each other out. The numbers are small enough
to add up by hand and see why the first tree picks one split over another.

1. Ice or bridge?
-----------------

Crossing the ice takes 4 seconds. The bridge takes 6. There’s a one-second
wait on one of the routes, so the ice is always faster. The trouble
is that a rough ride over the ice can damage a crate.

A load sensor gives us all we need to label each trip.

- **Empty (0)** — save time.
- **Loaded (1)** — protect the crate.

Leave the crate on the robot and move the ice to the lower route.
The green path switches sides. The label stays the same.

.. raw:: html
   :file: _templates/split.html

The numbers show the probability of the green route after one update.
All models get the ice, the load and the queue as inputs.

**Why trees?** A gradient-boosted tree (GBT) can put empty and loaded
trips in different leaves. Each leaf gets its own update. Split-RL uses
the labels to help choose splits and mix the gradients in each leaf.

A multilayer perceptron (MLP) shares weights across trips. Training
on a loaded trip can change what the robot does on an empty one too.

This example simplifies the paper’s
`FragileCrossing task <https://arxiv.org/pdf/2611.34799#page=19>`__
to a single choice. For the trees, see
`NVlabs/gbrl <https://github.com/NVlabs/gbrl>`__. For the agents and
scripts to reproduce the paper, see
`NVlabs/split_rl <https://github.com/NVlabs/split_rl>`__.

:download:`Download split.py <examples/split.py>` · :doc:`Open the notebook <tutorial>` · :doc:`Installation <quickstart>`

2. What if we average the gradients?
-------------------------------------------

Run ``python split.py`` on CPU with GBRL 1.2. The script tries all
eight combinations of ice, load and queue.

Each second costs one point on the time score. Taking a crate over
the ice costs two points on the cargo score. For each objective,
we subtract the lower route’s score from the upper route’s.

.. literalinclude:: examples/split.py
   :language: python
   :start-at: from itertools
   :end-at: steps = 100

Start with a loaded robot, ice on the upper route and a queue on the
lower one. The ice takes 4 seconds and the bridge takes 7. Going over
the ice saves 3 seconds but costs 2 cargo points.

Let *p* be the chance of taking the upper route. To get the gradient
of the expected return with respect to the upper route’s logit,
multiply the score difference by *p × (1 − p)*.

At first both routes are equally likely, so *p* = 0.5.

- Time gives us 0.25 × 3 = **+0.75**.
- Cargo gives us 0.25 × (−2) = **−0.50**.

The average is **+0.125**. Even with a crate on board, this update
makes the robot more likely to take the ice.

.. image:: images/split-gradients.png
   :class: gradient-plot
   :alt: The time gradient always points toward the ice. With a crate on board, the cargo gradient points toward the bridge.

Read the bottom row for the trip we just worked through. Bars pointing
right favor the upper route. Bars pointing left favor the lower one.
The two shaded rows are trips with a crate. There the ice cancels out and
the average only depends on the queue.

3. Training
-----------

- **MLP and GBT** train on the average of the two gradients. They do not
  use the labels.
- **Split-RL** gets both gradients and the labels.

Each call to ``step`` adds one tree. The gradients are negated because
GBRL minimizes a loss.

.. literalinclude:: examples/split.py
   :language: python
   :start-at: def train_trees
   :end-at: return np.stack(history)

The MLP has one hidden layer with 32 ReLU units. The output layer starts at
zero so that both routes are equally likely. The MLP results are averaged
over ten seeds.

.. literalinclude:: examples/split.py
   :language: python
   :start-at: def train_mlp
   :end-before: # Empty robots

4. How Split-RL scores a split
------------------------------

For each possible split, GBRL computes a Cosine or L2 score for
each objective. It multiplies each score by the objective’s share
of labels in the parent node and its weight in ``lambda_objs``.
Adding these scores gives the **base score**.

**Split score = base score × max(0, 1 − λ₀ × ρ × H)**

- **λ₀** (``lambda_penalty``) sets the size of the penalty.
- **ρ** measures how much the average gradients cancel each other
  out in the parent node. It’s 0 if they point the same way and 1
  if they’re equal and opposite.
- **H** measures how mixed the labels are after the split, relative
  to the parent.

Take the branch where the ice is on the upper route. If we split on
the queue, each child still has half empty trips and half loaded trips
(H = 1). If we split on load, each child has just one label (H = 0).
That split gets no penalty.

Each leaf mixes the average gradients using its own share of each
label and the objective weights. Setting ``lambda_penalty`` to zero
turns off the penalty. The leaf still uses the labels.

5. Results
----------

The robot should take the ice when it is empty and the bridge when it is
loaded. The plot shows the probability of that route, averaged over the
eight trips. Each update fits one tree or takes one Adam step.

.. image:: images/split-learning.png
   :class: gradient-plot
   :alt: After 100 updates Split-RL reaches 99.5%, the MLP 73.4% and the GBT 72.6%.

.. list-table:: Mean probability of taking the preferred route
   :header-rows: 1

   * - Policy
     - First update
     - 50 updates
     - 100 updates
   * - MLP
     - 50.1%
     - 64.2%
     - 73.4%
   * - GBT
     - 53.1%
     - 68.6%
     - 72.6%
   * - Split-RL
     - 62.2%
     - 98.9%
     - 99.5%

On loaded trips the GBT learns to avoid the queue instead of the ice.
Split-RL separates loaded and empty trips and takes the bridge when loaded.
See the `paper <https://arxiv.org/abs/2611.34799>`__ for larger tasks and for
baselines that also use the labels.

Configuration and inputs
------------------------

Your RL code collects the samples, computes a policy gradient for
each objective and gives each sample a label. It also handles any
constraints, such as a limit on total cost.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Meaning
   * - ``n_objs``
     - Number of objectives. The default is 1.
   * - ``lambda_objs``
     - One weight per objective. GBRL uses these weights to score splits
       and update the policy in each leaf. All weights start at 1.
   * - ``lambda_penalty``
     - How much to penalize splits that leave labels mixed when gradients
       conflict. The default is 1.0. Set it to 0.0 to turn off the penalty.
   * - ``obj_labels``
     - Pass one objective index per sample to ``step``. Use integers from
       0 to ``n_objs - 1``. You can also store these integers in a float32
       array. If you omit the labels, every sample gets label 0.

For a single ensemble, pass gradients with shape
``(n_objs, n_samples, output_dim)``. With one objective you can also use
``(n_samples, output_dim)``. Supply a gradient for every objective on
every sample, even when the label gives one objective priority.

For each observation, ``predict_densities`` looks at the leaf it reaches
in each tree and averages the label proportions across those leaves.
Each row sums to 1 once you’ve trained the model. Before training,
you’ll get zeros. These numbers tell you how common each label was
in those leaves. They don’t tell you how safe an action is.

Actor and critics
-----------------

``ActorCritic`` provides a policy and a scalar reward critic.
``CostActorCritic`` adds a scalar cost critic and returns
``(policy, reward_value, cost_value)``.

The :doc:`notebook <tutorial>` includes a complete two-objective
``CostActorCritic`` update. See the :doc:`actor-critic API <models/actor_critic>`
and :doc:`Split-RL learners <learners/cost_actor_critic>` for individual methods.

With a shared tree (``shared_tree_struct=True``), ``output_dim`` is the policy
width plus two, and the three optimizers cover the policy columns, the reward
column, and the cost column. With separate trees, each model's optimizer
indices are relative to that model.

Only the policy uses multiple objectives. Pass the critic gradients as
usual. ``step`` puts them in objective block 0. With separate trees,
``actor_step`` accepts ``obj_labels``, while ``critic_step`` and
``cost_critic_step`` update their critics independently.

``step`` accepts NumPy arrays, PyTorch tensors, or a tuple with one
policy-gradient array per objective. ``CostActorCritic.get_grads()`` returns the
policy, reward, and cost gradients.

Loading older models
--------------------

Models saved with GBRL 1.1.2 through 1.1.9 load as single-objective models
(``n_objs=1``, objective weight 1, no conflict penalty). Saving them again
writes the current format. Models from earlier versions cannot be loaded.
Older model files can only be loaded on the same kind of platform they were
saved on.

Limitations
-----------

- Multi-objective models (``n_objs > 1``) train with ``step`` only. You can’t use
  ``fit`` here.
- ``control_variates`` is not supported with ``n_objs > 1``.
- Monotonic constraints apply to objective 0 only.
- Multi-objective training is supported on CPU and CUDA, for greedy and
  oblivious trees, with both Cosine and L2 split scores.

Citation
--------

For the Split-RL method, agents or experiments, cite
`Split-RL: Local Conflict Resolution in Reinforcement Learning <https://arxiv.org/abs/2611.34799>`__
(NeurIPS 2026).

.. literalinclude:: _templates/split_rl.bib
   :language: bibtex
