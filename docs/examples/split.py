"""MLP, GBT and Split-RL on a small routing problem.

Run with --save to regenerate the plots.
"""
from itertools import product
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from gbrl.models import GBTModel

# All combinations of ice, load and queue.
# ice = 1: ice on the upper route. queue = 1: queue on the lower route.
obs = np.array(list(product([-1, 1], [0, 1], [-1, 1])), dtype=np.float32)
ice, loaded, queue = obs.T
labels = loaded.astype(np.int32)  # 0: time, 1: cargo

# Return of the upper route minus return of the lower route.
speed = 2 * ice + queue
cargo = -2 * ice * loaded
signals = np.stack([speed, cargo])[:, :, None]
average = signals.mean(axis=0)
steps = 100


def train_trees(signal, split=False):
    model = GBTModel(
        input_dim=3, output_dim=1, device="cpu",
        tree_struct=dict(max_depth=2, grow_policy="greedy", n_bins=8,
                         min_data_in_leaf=1, par_th=1024),
        optimizers=dict(algo="SGD", lr=1.0, start_idx=0, stop_idx=1),
        params=dict(n_objs=2 if split else 1, split_score_func="L2"),
    )
    p = np.full((len(obs), 1), 0.5, dtype=np.float32)  # P(upper route)
    history = [p[:, 0]]
    for _ in range(steps):
        grads = -p * (1 - p) * signal
        model.step(X=obs, grads=grads, obj_labels=labels if split else None)
        logits = model(obs, requires_grad=False, tensor=False).reshape(-1, 1)
        p = 1 / (1 + np.exp(-logits))
        history.append(p[:, 0])
    return np.stack(history)


def train_mlp(signal, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    x, signal = torch.from_numpy(obs), torch.from_numpy(signal)
    history = [net(x).sigmoid().detach().numpy()[:, 0]]
    for _ in range(steps):
        loss = -(net(x).sigmoid() * signal).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(net(x).sigmoid().detach().numpy()[:, 0])
    return np.stack(history)


policies = {
    "MLP": np.mean([train_mlp(average, seed) for seed in range(10)], axis=0),
    "GBT": train_trees(average),
    "Split-RL": train_trees(signals, split=True),
}

# Empty robots should take the ice, loaded robots should take the bridge.
upper_preferred = (ice == 1) != (loaded == 1)
scores = {}
for name, p_upper in policies.items():
    scores[name] = np.where(upper_preferred, p_upper, 1 - p_upper).mean(axis=1)
    print(f"{name:8}  1 update {scores[name][1]:.1%}   {steps} updates {scores[name][-1]:.1%}")


def plot_gradients():
    rows = ice == 1
    values = {"Time": speed[rows], "Cargo": cargo[rows], "Average": average[rows, 0]}
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.2), sharey=True, layout="constrained")
    for ax, (title, signal) in zip(axes, values.items()):
        grad = 0.25 * signal
        ax.axhspan(1.5, 3.5, color="#fff2df")
        ax.axvline(0, color="#60756b", lw=1)
        ax.barh(range(4), grad, height=0.45,
                color=np.where(grad > 0, "#08704e", "#b55216"))
        ax.set(title=title, xlim=(-0.84, 0.84), ylim=(3.5, -0.5), xticks=[-0.5, 0, 0.5])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    axes[0].set_yticks(range(4), ["Empty, upper queue", "Empty, lower queue",
                                "Loaded, upper queue", "Loaded, lower queue"])
    fig.supxlabel("← lower route                         upper route →", fontsize=11)
    return fig


def plot_learning():
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for name, color in (("MLP", "#636899"), ("GBT", "#a65b1a"), ("Split-RL", "#08704e")):
        ax.plot(range(steps + 1), 100 * scores[name], color=color, lw=2.5, label=name)
    ax.set(xlabel="Training updates", ylabel="Probability of preferred route (%)",
           xlim=(0, steps), xticks=range(0, steps + 1, 10), ylim=(45, 102))
    ax.grid(axis="y", color="#dbe5dc")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.legend(frameon=False, loc="lower right")
    return fig


if "--save" in sys.argv:
    plot_gradients().savefig("split-gradients.png", dpi=180)
    plot_learning().savefig("split-learning.png", dpi=180)
else:
    plot_gradients()
    plot_learning()
    plt.show()
