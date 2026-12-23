"""Execute each standalone example and then the notebook in cell order."""
import json
from pathlib import Path
import runpy

import numpy as np

docs = Path(__file__).resolve().parent
for script in sorted((docs / "examples").glob("*.py")):
    print(f"Running {script.name}", flush=True)
    result = runpy.run_path(str(script), run_name="__main__")
    if script.name == "split.py":
        ice, loaded, queue = result["obs"].T
        np.testing.assert_array_equal(result["speed"] * result["cargo"] < 0, loaded == 1)

        # Check the first-tree probabilities shown on the interactive map.
        logits = {
            "GBT": ice * (1 - loaded) / 4,
            "Split-RL": ice * (1 - 2 * loaded) / 2,
        }
        for name, logit in logits.items():
            np.testing.assert_allclose(result["policies"][name][1], 1 / (1 + np.exp(-logit)), atol=1e-6)
        for name, history in result["policies"].items():
            assert history.shape == (result["steps"] + 1, 8) and ((history >= 0) & (history <= 1)).all()
            np.testing.assert_allclose(history[0], 0.5)
        np.testing.assert_allclose(result["scores"]["Split-RL"][[50, 100]], [0.989, 0.995], atol=0.0005)
        np.testing.assert_allclose(result["scores"]["GBT"][[50, 100]], [0.686, 0.726], atol=0.0005)

notebook = docs.parent / "tutorial.ipynb"
namespace = {"__name__": "__main__"}
for i, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
    if cell["cell_type"] == "code":
        name = f"{notebook.name} cell {i + 1}"
        print(f"Running {name}", flush=True)
        exec(compile("".join(cell["source"]), name, "exec"), namespace)
