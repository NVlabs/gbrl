import numpy as np
from gbrl.models import GBTModel

x = np.arange(8, dtype=np.float32).reshape(-1, 1)
y = (x >= 4).astype(np.float32)
model = GBTModel(
    input_dim=1, output_dim=1,
    tree_struct={"max_depth": 1, "grow_policy": "oblivious", "n_bins": 8},
    optimizers={"algo": "SGD", "lr": 0.3, "start_idx": 0, "stop_idx": 1},
    device="cpu",
)
model.fit(x, y, iterations=10, shuffle=False)
pred = model(x, requires_grad=False, tensor=False).reshape(y.shape)
print(pred.ravel().round(2))
assert model.get_num_trees() == 10
assert pred[0, 0] < 0.1 and pred[-1, 0] > 0.9
