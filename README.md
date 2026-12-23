# Gradient Boosting Reinforcement Learning (GBRL)
GBRL is a Python-based Gradient Boosting Trees (GBT) library, similar to popular packages such as [XGBoost](https://xgboost.readthedocs.io/en/stable/), [CatBoost](https://catboost.ai/), but specifically designed and optimized for reinforcement learning (RL). GBRL is implemented in C++/CUDA aimed to seamlessly integrate within popular RL libraries. 

[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/NVlabs/gbrl/blob/master/LICENSE)
[![PyPI version](https://badge.fury.io/py/gbrl.svg)](https://badge.fury.io/py/gbrl)

## Overview

GBRL adapts the power of Gradient Boosting Trees to the unique challenges of RL environments, including non-stationarity and the absence of predefined targets. The following diagram illustrates how GBRL uses gradient boosting trees in RL:

![GBRL Diagram](https://github.com/NVlabs/gbrl/raw/master/docs/images/gbrl_diagram.png)

GBRL features a shared tree-based structure for policy and value functions, significantly reducing memory and computational overhead, enabling it to tackle complex, high-dimensional RL problems.

## Key Features: 
- GBT Tailored for RL: GBRL adapts the power of Gradient Boosting Trees to the unique challenges of RL environments, including non-stationarity and the absence of predefined targets.
- Optimized Actor-Critic Architecture: GBRL features a shared tree-based structure for policy and value functions. This significantly reduces memory and computational overhead, enabling it to tackle complex, high-dimensional RL problems.
- Hardware Acceleration: GBRL leverages CUDA for hardware-accelerated computation, ensuring efficiency and speed.
- Seamless Integration: GBRL is designed for easy integration with popular RL libraries. We implemented GBT-based actor-critic algorithm implementations (A2C, PPO, and AWR) in stable_baselines3 [GBRL_SB3](https://github.com/NVlabs/gbrl_sb3). 
- Split-RL: Multi-objective gradients, conflict-aware tree splitting, and reward/cost critics for RL with competing objectives.

## Split-RL

A robot can save time by crossing a frozen river. If it’s carrying a
fragile crate, we’d rather it took the bridge. A load sensor tells us
when to put the crate first. The robot still has to learn which way
to turn.

Split-RL uses labels like these to decide where to split a tree and how
to combine gradients in each leaf. You only need the labels during
training. The [routing example](docs/examples/split.py) compares Split-RL
with an MLP and a GBT.

- **Agents and experiments** — [NVlabs/split_rl](https://github.com/NVlabs/split_rl) contains the constrained and offline RL agents, baselines, and scripts to reproduce the paper.
- **Build your own agent** with the tree models in [NVlabs/gbrl](https://github.com/NVlabs/gbrl). The [Split-RL guide](docs/split_rl.rst) covers split scoring, data shapes, examples, and limitations.

For reward and cost objectives, `CostActorCritic` provides a policy and separate
reward and cost value estimates. Configure `n_objs`, `lambda_objs`, and `lambda_penalty`, and pass objective labels
to `step`. The implementation includes CPU and CUDA paths for greedy and
oblivious trees.

For the Split-RL method, agents, or experiments, cite [Split-RL: Local Conflict Resolution in Reinforcement Learning](https://arxiv.org/abs/2611.34799) (NeurIPS 2026).

<details>
<summary>Split-RL BibTeX</summary>

```bibtex
@inproceedings{fuhrer2026splitrl,
  title={Split-{RL}: Local Conflict Resolution in Reinforcement Learning},
  author={Benjamin Fuhrer and Chen Tessler and Gal Dalal},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://arxiv.org/abs/2611.34799}
}
```

</details>

## Performance

The following results, obtained using the `GBRL_SB3` repository, demonstrate the performance of PPO with GBRL compared to neural-networks across various scenarios and environments:

![PPO GBRL results in stable_baselines3](https://github.com/NVlabs/gbrl/raw/master/docs/images/relative_ppo_performance.png)

## Getting started
### Dependencies
- Python 3.9 - 3.13

### Installation
GBRL provides pre-compiled binaries for easy installation. Choose **one** of the following options:

**CPU-only installation** (default):  
```pip install gbrl```

**GPU-enabled installation** (supports CUDA 11 - 13):  
```pip install gbrl-gpu```

For further installation details and dependencies see the documentation. 

### Usage Example
[Read the tutorial](https://nvlabs.github.io/gbrl/tutorial.html) or run [tutorial.ipynb](tutorial.ipynb) with Gymnasium installed. It covers regression, CartPole, SHAP and a Split-RL routing example on CPU.

## Current Supported Features
### Tree Fitting
- Greedy (Depth-wise) tree building - (CPU/GPU)  
- Oblivious (Symmetric) tree building - (CPU/GPU)  
- L2 split score - (CPU/GPU)  
- Cosine split score - (CPU/GPU) 
- Uniform based candidate generation - (CPU/GPU)
- Quantile based candidate generation - (CPU/GPU)
- Supervised learning fitting / Multi-iteration fitting - (CPU/GPU)
    - MultiRMSE loss (only)
    - All registered optimizers must use SGD (Adam is not supported, on CPU or GPU)
- Categorical inputs
- Input feature weights - (CPU/GPU)
- Monotonic constraints - (CPU/GPU, oblivious trees; the whole model must use SGD, Adam is not allowed on any output)
- Split-RL multi-objective training - (CPU/GPU, greedy and oblivious trees; trained with `step`, not `fit`; no control variates)

### GBT Inference

- SGD optimizer - (CPU/GPU)
- ADAM optimizer - (CPU only)
- Control Variates (gradient variance reduction technique) - (CPU only)
- Shared Tree for policy and value function - (CPU/GPU)
- Linear and constant learning rate scheduler - (CPU/GPU, linear scheduler GPU only for Oblivious trees)
- Separate optimizer ranges for policy, reward and cost outputs (use SGD for all outputs on GPU)
- SHAP value calculation (optimizer-aware; `return_base=True` gives values that reconstruct the prediction)

# Documentation 
For comprehensive documentation, visit the [GBRL documentation](https://nvlabs.github.io/gbrl/).

# Contributing
To contribute to GBRL, please review and sign the Contributor License Agreement (CLA) available at: [https://github.com/NVlabs/gbrl/blob/master/CLA.md](https://github.com/NVlabs/gbrl/blob/master/CLA.md)

# Cite GBRL

For the GBRL tree library, cite the [ICML 2025 paper](https://arxiv.org/abs/2407.08250).

```bibtex
@inproceedings{fuhrer2025gradient,
  title={Gradient Boosting Reinforcement Learning},
  author={Benjamin Fuhrer and Chen Tessler and Gal Dalal},
  booktitle={Forty-second International Conference on Machine Learning},
  year={2025},
  url={https://arxiv.org/abs/2407.08250}
}
```

# Licenses
Copyright © 2024-2026, NVIDIA Corporation. All rights reserved.

This work is made available under the NVIDIA MIT License. Click [here](https://github.com/NVlabs/gbrl/blob/master/LICENSE) to view a copy of this license.
