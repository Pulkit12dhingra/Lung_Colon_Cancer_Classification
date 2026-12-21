import ast
import json
import unittest
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "lung-and-colon (1).ipynb"


def generator_shuffle_settings():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    settings = {}
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                names = [target.id for target in node.targets if isinstance(target, ast.Name)]
                if len(names) != 1 or names[0] not in {"training", "validation"}:
                    continue
                call = node.value
                if not isinstance(call, ast.Call):
                    continue
                if not (isinstance(call.func, ast.Attribute) and call.func.attr == "flow_from_directory"):
                    continue
                shuffle = next((kw.value for kw in call.keywords if kw.arg == "shuffle"), None)
                settings[names[0]] = shuffle
    return settings


class TrainingGeneratorConfigTests(unittest.TestCase):
    def test_training_generator_shuffles_samples(self):
        settings = generator_shuffle_settings()
        self.assertIsInstance(settings.get("training"), ast.Constant)
        self.assertIs(settings["training"].value, True)

    def test_validation_generator_preserves_sample_order(self):
        settings = generator_shuffle_settings()
        self.assertIsInstance(settings.get("validation"), ast.Constant)
        self.assertIs(settings["validation"].value, False)

    def test_all_notebook_code_cells_parse(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") == "code":
                source = "".join(cell.get("source", []))
                if source.strip():
                    ast.parse(source, filename=f"notebook-cell-{index}")


if __name__ == "__main__":
    unittest.main()
