from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from gbrl.models import GBTModel

x = np.arange(16, dtype=np.float32).reshape(-1, 2)
y = (x[:, :1] >= 8).astype(np.float32)

def new_model():
    return GBTModel(
        input_dim=2, output_dim=1,
        tree_struct={"max_depth": 2, "grow_policy": "oblivious", "n_bins": 8},
        optimizers={"algo": "SGD", "lr": 0.2, "start_idx": 0, "stop_idx": 1},
        device="cpu",
    )

def predict(m):
    return m(x, requires_grad=False, tensor=False).reshape(-1, 1)

model = new_model()
model.fit(x, y, iterations=5, shuffle=False)
phi, base = model.shap(x, return_base=True)
np.testing.assert_allclose(base + phi.sum(axis=1), predict(model), atol=1e-5)

rebuilt = new_model()
rebuilt.set_bias(model.learner.get_bias())  # Bias lives outside the trees.
predict(rebuilt)  # Initialize the feature layout before inserting trees.
for i in range(model.get_num_trees()):
    rebuilt.add_tree(model.get_tree(i))
np.testing.assert_allclose(predict(rebuilt), predict(model), atol=1e-5)

with TemporaryDirectory() as folder:
    path = str(Path(folder) / "example")
    model.save_learner(path)
    restored = GBTModel.load_learner(path, device="cpu")
    np.testing.assert_allclose(predict(restored), predict(model), atol=1e-5)
    model.export_learner(path, modelname="example")
    assert Path(path + ".h").is_file()

print("Exported trees", model.get_export_data()["n_trees"])
