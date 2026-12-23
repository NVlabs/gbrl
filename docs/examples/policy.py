import torch
from torch.distributions import Categorical
from gbrl.models import ParametricActor

# A contextual bandit. Action 0 wins on the left and action 1 on the right.
states = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
actions = torch.tensor([0, 1, 0, 1])
rewards = torch.tensor([1.0, -1.0, -1.0, 1.0])
agent = ParametricActor(
    input_dim=1, output_dim=2,
    tree_struct={"max_depth": 1, "n_bins": 4, "grow_policy": "greedy"},
    policy_optimizer={"algo": "SGD", "lr": 0.5, "start_idx": 0, "stop_idx": 2},
    device="cpu",
)

logits = agent(states)
loss = -(Categorical(logits=logits).log_prob(actions) * rewards).mean()
loss.backward()
agent.step(states)

probabilities = agent(states, requires_grad=False).softmax(dim=1)
print(probabilities)
assert probabilities.argmax(dim=1).tolist() == [0, 0, 1, 1]
