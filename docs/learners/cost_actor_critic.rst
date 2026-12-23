Split-RL learners
=================

:doc:`../models/actor_critic` selects the learner according to
``shared_tree_struct``. The shared learner places the policy, reward and
cost outputs in a single ensemble. The separate learner gives each its own
ensemble. See :doc:`../split_rl` for gradient shapes and objective labels.

.. autoclass:: gbrl.learners.cost_actor_critic_learner.SharedCostActorCriticLearner
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gbrl.learners.cost_actor_critic_learner.SeparateCostActorCriticLearner
   :members:
   :undoc-members:
   :show-inheritance:
