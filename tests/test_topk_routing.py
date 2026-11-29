"""CPU routing regression tests; no CUDA scan, checkpoints or datasets are used."""
import ast
import copy
from numbers import Integral
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
TREE = ast.parse((ROOT / "models/specmoe_mamba_layers.py").read_text())
VALIDATOR = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "validate_moe_topk")
SCAN = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "cross_selective_scan")
ROUTING = next(n for n in SCAN.body if isinstance(n, ast.If) and ast.unparse(n.test) == "dir_gate is not None")
# Execute the exact production routing statements, without the preceding CUDA scan.
BODY = []
for node in ROUTING.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "lb_loss" for t in node.targets):
        break
    BODY.append(copy.deepcopy(node))
FUNCTION = ast.parse("def route(x, dir_gate, moe_topk=2):\n    pass").body[0]
FUNCTION.body = BODY + [ast.Return(ast.Tuple([ast.Name(n, ast.Load()) for n in ("prob", "mask", "prob_sparse")], ast.Load()))]
SCOPE = {"torch": torch, "Integral": Integral}
exec(compile(ast.fix_missing_locations(ast.Module([VALIDATOR, FUNCTION], type_ignores=[])), "production_routing", "exec"), SCOPE)


class RoutingTests(unittest.TestCase):
    def test_each_k_and_default(self):
        torch.manual_seed(7)
        logits = torch.randn(2, 4, 3, 5, dtype=torch.float64)
        for k in (1, 2, 3, 4):
            prob, mask, weight = SCOPE["route"](logits, lambda x: x, k)
            self.assertTrue(torch.equal(mask.sum(1), torch.full((2, 3, 5), float(k))))
            self.assertTrue(torch.equal(weight[mask == 0], torch.zeros_like(weight[mask == 0])))
            self.assertTrue(torch.allclose(prob.sum(1), torch.ones_like(prob[:, 0])))
            self.assertTrue(torch.allclose(weight.sum(1), torch.ones_like(weight[:, 0]), atol=5e-6))
        actual = SCOPE["route"](logits, lambda x: x)[2]
        prob = torch.softmax(logits / 1.0, dim=1)
        _, indices = torch.topk(prob, k=2, dim=1)
        mask = torch.zeros_like(prob).scatter_(1, indices, 1.0)
        legacy = prob * mask
        legacy = legacy / (legacy.sum(dim=1, keepdim=True) + 1e-6)
        self.assertTrue(torch.equal(actual, legacy))
        dense = SCOPE["route"](logits, lambda x: x, 4)[2]
        self.assertFalse(torch.allclose(dense, torch.full_like(dense, 0.25)))

    def test_invalid_k(self):
        for value in (0, 5, -1, True, 1.5, "2", None):
            with self.assertRaises(ValueError):
                SCOPE["validate_moe_topk"](value)

    def test_model_configuration_and_checkpoint_compatibility(self):
        import sys
        sys.path.insert(0, str(ROOT))
        try:
            from models.specmoe_mamba import SpecMoEMambaRestorationNet
            from models.specmoe_mamba_layers import SS2D
        except ImportError as exc:
            self.skipTest("Model dependencies unavailable: " + str(exc))
        options = dict(dim=8, num_blocks=(1, 1, 1), num_refinement_blocks=1)
        baseline = SpecMoEMambaRestorationNet(**options)
        state = baseline.state_dict()
        for k in (1, 2, 3, 4):
            model = SpecMoEMambaRestorationNet(**options, moe_topk=k)
            modules = [m for m in model.modules() if isinstance(m, SS2D)]
            self.assertTrue(modules)
            self.assertTrue(all(m.moe_topk == k for m in modules))
            self.assertEqual(list(state), list(model.state_dict()))
            result = model.load_state_dict(state, strict=True)
            self.assertEqual(result.missing_keys, [])
            self.assertEqual(result.unexpected_keys, [])
            # Inspect the real forwarding API; this callback does not run a scan.
            for module in modules:
                def record(*args, **kwargs):
                    return kwargs["moe_topk"]
                self.assertEqual(module.forward_corev2(None, cross_selective_scan=record), k)


if __name__ == "__main__":
    unittest.main()
