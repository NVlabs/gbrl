import numpy as np
from gbrl.models import GBTModel

# Preserve numbers and strings as distinct column types.
x = np.array([[1.0, "red"], [1.0, "green"], [2.0, "red"], [2.0, "green"]],
             dtype=object)
y = np.array([[0], [1], [0], [1]], dtype=np.float32)
model = GBTModel(
    input_dim=2, output_dim=1,
    tree_struct={"max_depth": 1, "grow_policy": "greedy", "n_bins": 4},
    optimizers={"algo": "SGD", "lr": 0.3, "start_idx": 0, "stop_idx": 1},
    params={"feature_weights": [0.5, 1.0]},
    device="cpu",
)
model.fit(x, y, iterations=5, shuffle=False)
pred = model(x, requires_grad=False, tensor=False).reshape(-1)
print(pred)
assert pred[0] < pred[1]
