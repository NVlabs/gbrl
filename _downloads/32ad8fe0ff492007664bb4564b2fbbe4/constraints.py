import numpy as np
from gbrl.models import GBTModel

x = np.linspace(0, 1, 32, dtype=np.float32).reshape(-1, 1)
targets = np.column_stack([x, 1 - x])
model = GBTModel(
    input_dim=1, output_dim=2,
    tree_struct={"max_depth": 3, "grow_policy": "oblivious", "n_bins": 16},
    optimizers={"algo": "SGD", "start_idx": 0, "stop_idx": 2,
                "lr": 0.3, "scheduler": "Linear", "stop_lr": 0.05, "T": 20},
    params={"monotonic_constraints": {0: ("increasing", 0)}},
    device="cpu",
)
model.fit(x, targets, iterations=20, shuffle=False)
pred = model(x, requires_grad=False, tensor=False)
assert np.all(np.diff(pred[:, 0]) >= -1e-6)
print(pred[[0, -1]])
