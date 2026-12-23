Models
======

Import model classes from ``gbrl.models``. Use :doc:`base_gbt` to look up
shared methods such as ``shap``, ``get_tree`` and ``set_device``.
See :doc:`../configuration` for constructor settings.

.. list-table::
   :header-rows: 1

   * - Task
     - Class
   * - Regression or custom gradients
     - :doc:`gbt`
   * - Discrete policy logits
     - :doc:`parametric_actor`
   * - Continuous actions with a Gaussian policy
     - :doc:`gaussian_actor`
   * - Policy and reward value
     - :doc:`actor_critic`
   * - Policy, reward value and cost value
     - :ref:`CostActorCritic <cost-actor-critic>`
   * - Action values for discrete actions
     - :doc:`discrete_critic`
   * - Parameters of a continuous-action value function
     - :doc:`continuous_critic`

.. toctree::
   :maxdepth: 1
   :caption: Classes:

   base_gbt
   gbt
   actor_critic
   continuous_critic
   discrete_critic
   gaussian_actor
   parametric_actor
