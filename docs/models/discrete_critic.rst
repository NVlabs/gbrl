DiscreteCritic
==============

GBRL model tailored for discrete-action Q-learning tasks. Represents Q-values as a tree ensemble and supports target network approximations by omitting the latest boosting steps, enabling stable training in DQN-like settings.

.. autoclass:: gbrl.models.critic.DiscreteCritic
   :members:
   :special-members: __call__
   :undoc-members:
   :show-inheritance:
