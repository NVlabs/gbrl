Feature Support Matrix
======================

Compare CPU and GPU support for greedy and oblivious trees.

============================  =========  =========
Feature                       Greedy     Oblivious
============================  =========  =========
Tree fitting                  CPU, GPU   CPU, GPU
Monotonic constraints (SGD)   —          CPU, GPU
Linear LR scheduler           CPU        CPU, GPU
Constant LR scheduler         CPU, GPU   CPU, GPU
Adam optimizer                CPU        CPU
SGD optimizer                 CPU, GPU   CPU, GPU
Control variates              CPU        CPU
Split-RL (multi-objective)    CPU, GPU   CPU, GPU
============================  =========  =========

.. note::

   Monotonic constraints apply to the output dimensions covered by the optimizer
   (``start_idx`` to ``stop_idx-1``). They require **SGD**: GBRL raises a ``ValueError``
   if *any* optimizer on the model uses Adam, and ``MultiGBTLearner`` does not support
   them at all. See :doc:`examples` for details.

.. note::

   Split-RL models (``n_objs > 1``) train through ``step``; ``fit`` and control
   variates are not supported with multiple objectives. See :doc:`split_rl`.
