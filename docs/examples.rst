Examples
========

Each script runs independently on CPU with GBRL installed. The
:doc:`notebook <tutorial>` walks through a longer training loop and includes
the extra Gymnasium installation step.

.. _rl-using-gbrl:

Update a discrete policy
------------------------

This one-step bandit has two actions. The best action changes with the
sign of the observation. The batch contains both positive and negative
rewards. After one update, the policy should favor action 0 on the left
and action 1 on the right.

.. literalinclude:: examples/policy.py
   :language: python

:download:`Download policy.py <examples/policy.py>`

For complete algorithms, see the
`Stable-Baselines3 integrations <https://github.com/NVlabs/gbrl_sb3>`__
or the :doc:`Split-RL guide <split_rl>` for competing objectives.

Ice or bridge?
--------------

Compare an MLP, a GBT and Split-RL on a small problem with two conflicting
objectives. The :doc:`Split-RL guide <split_rl>` explains the example.

:download:`Download split.py <examples/split.py>`

Train a shared actor and critic
-------------------------------

Use the first two output columns for action logits and the third for a
reward value. The policy loss uses a detached advantage so only the value
loss trains the critic. A single call to ``step`` adds a tree for both.

.. literalinclude:: examples/actor_critic.py
   :language: python

:download:`Download actor_critic.py <examples/actor_critic.py>`

To add a cost critic, see the final section of the :doc:`tutorial`.

.. _basic-usage-training-saving-loading-copying:
.. _basic-imports-and-preprocessing:
.. _pre-process-data:
.. _setting-up-a-gbrl-model:
.. _incremental-learning:
.. _manually-calculated-gradients:
.. _multiple-boosting-iterations:

Choose a training loop
----------------------

- **Fixed targets.** Start with :doc:`quickstart`. Use ``fit`` to add several
  trees using MultiRMSE, SGD and a single objective.
- **A differentiable loss.** Call the model, compute a loss averaged over
  samples, call ``loss.backward()``, then call ``step``. The model multiplies
  stored gradients by the batch size. For multiple outputs, sum over
  output columns before taking the batch mean.
- **Explicit gradients.** Pass the per-sample gradient of the loss to
  ``step``. The :doc:`tutorial` verifies that this reproduces the autograd
  update. For multiple objectives, supply one block per objective as in
  :doc:`split_rl`.

Mix categories and numbers
--------------------------

Use a NumPy object array to preserve numeric columns alongside strings.
A plain array of mixed values can convert every entry to a string.
Keep column types and order consistent between training and inference.
Here the category predicts the target even when the first feature is fixed.

.. literalinclude:: examples/mixed_features.py
   :language: python

:download:`Download mixed_features.py <examples/mixed_features.py>`

.. _saving-loading-and-copying-a-gbrl-model:
.. _explainability:

Explain, save and export a model
--------------------------------

The following checks exercise three different representations of a model.

- ``shap(..., return_base=True)`` returns attributions with shape
  ``(samples, features, outputs)`` and a base with shape ``(samples, outputs)``.
  Summing over features and adding the base reconstructs the predictions.
- ``get_tree`` and ``add_tree`` transfer individual trees. Initialize the
  destination feature layout, copy the bias separately and use matching
  optimizer settings and tree order.
- Save a checkpoint to resume training. For inference, export a C header
  or retrieve NumPy arrays with ``get_export_data()``. Use numerical
  oblivious trees and SGD for this export path.

.. literalinclude:: examples/inspect_model.py
   :language: python

:download:`Download inspect_model.py <examples/inspect_model.py>`

For a single tree, ``tree_shap(i, x, return_base=True)`` reconstructs that
tree's contribution. With SGD the base is shared across samples. With Adam,
GBRL holds earlier optimizer state fixed for each sample while evaluating
alternative leaves. The result reconstructs that sample's prediction,
but does not recompute every possible earlier tree history. See the
:doc:`tutorial` for an explanation of a CartPole action.

.. _learning-rate-schedulers:
.. _constant-scheduler-default:
.. _linear-scheduler:
.. _monotonic-constraints:
.. _setting-monotonic-constraints:
.. _combining-schedulers-and-constraints:

Schedule learning and enforce monotonicity
------------------------------------------

Constrain the first output to increase with feature 0. The second output
can still decrease. The check below compares adjacent predictions in order
of increasing input. Pass constraints inside ``params``.

.. literalinclude:: examples/constraints.py
   :language: python

:download:`Download constraints.py <examples/constraints.py>`

See :doc:`configuration` for the schedule formula, constraint directions
and restrictions.
