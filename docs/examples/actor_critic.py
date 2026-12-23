import torch
from torch.distributions import Categorical
from gbrl.models import ActorCritic

# A small batch of states, sampled actions and observed returns.
states = torch.tensor([[-1.0], [-1.0], [1.0], [1.0]])
actions = torch.tensor([0, 1, 0, 1])
returns = torch.tensor([2.0, -1.0, -1.0, 2.0])
agent = ActorCritic(
    input_dim=1, output_dim=3, shared_tree_struct=True,
    tree_struct={"max_depth": 1, "n_bins": 4, "grow_policy": "oblivious"},
    policy_optimizer={"algo": "SGD", "lr": 0.1, "start_idx": 0, "stop_idx": 2},
    value_optimizer={"algo": "SGD", "lr": 0.2, "start_idx": 2, "stop_idx": 3},
    device="cpu",
)
logits, values = agent(states)
advantage = returns - values.reshape_as(returns)
logp = Categorical(logits=logits).log_prob(actions)
policy_loss = -(logp * advantage.detach()).mean()
value_loss = 0.5 * advantage.square().mean()
(policy_loss + value_loss).backward()
agent.step(states)

new_logits, new_values = agent(states, requires_grad=False)
assert new_logits.shape == (4, 2) and new_values.numel() == 4
assert new_logits.argmax(dim=1).tolist() == [0, 0, 1, 1]
print(new_logits, new_values)
