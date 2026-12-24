import csv
import json
from pathlib import Path
import unittest

import torch
from torch import nn

from scripts.profile_tca import profile_forward
from scripts.profile_vit import trace_vit


RESULTS = Path(__file__).resolve().parents[1] / "results"


class SharedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fiu = nn.Module()
        self.fiu.encoder = nn.Linear(3, 3, bias=False).requires_grad_(False)
        self.tied = self.fiu.encoder
        self.scale = nn.Parameter(torch.ones(3))
        self.unused = nn.Parameter(torch.zeros(5))

    def forward(self, value):
        return self.scale * self.tied(self.fiu.encoder(value))


class ProfileTests(unittest.TestCase):
    def test_shared_weights_frozen_operations_and_unused_parameters(self):
        model = SharedModel().eval()
        value = torch.ones(2, 3)
        output, profile = profile_forward(model, value)
        torch.testing.assert_close(output, model(value))
        self.assertEqual(profile["registered"], dict(total=17, trainable=8, frozen=9))
        self.assertEqual(profile["used"], dict(total=12, trainable=3, frozen=9))
        self.assertEqual(profile["modules"]["fiu.encoder"]["calls"], 2)
        self.assertEqual(profile["supported_flops"], 2 * 2 * 3 * 3 * 2)
        self.assertFalse(model.fiu.encoder._forward_hooks)
        with self.assertRaisesRegex(ValueError, "eval"):
            profile_forward(model.train(), value)

    def test_cached_prior_is_registered_but_not_executed(self):
        class CachedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.depth_prior = nn.Linear(3, 3).requires_grad_(False)
                self.stereo = nn.Linear(3, 3, bias=False)

            def forward(self, image, mono_depth=None):
                cue = self.depth_prior(image) if mono_depth is None else mono_depth
                return self.stereo(image) + cue

        model = CachedModel().eval()
        image = torch.ones(2, 3)
        cached = model.depth_prior(image)
        output, report = profile_forward(model, image, mono_depth=cached)
        torch.testing.assert_close(output, model(image))
        prior = report["modules"]["depth_prior"]
        self.assertEqual(prior["registered"]["frozen"], 12)
        self.assertEqual(prior["used"]["total"], 0)
        self.assertEqual(prior["supported_flops"], 0)
        self.assertEqual(report["used"]["total"], 9)
        self.assertNotIn("active_prior", report)
        model.depth_prior = None
        _, unloaded = profile_forward(model, image, mono_depth=cached)
        self.assertNotIn("active_prior", unloaded)
        self.assertEqual(unloaded["used"], report["used"])
        self.assertEqual(unloaded["supported_flops"], report["supported_flops"])

    def test_published_profile(self):
        folder = RESULTS / "reference_impl"
        profile = json.loads((folder / "vits_profile.json").read_text(encoding="utf-8"))
        with (folder / "vits_parameters.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["module"]
                item = profile if name == "total" else profile["modules"][name]
                self.assertEqual(item["registered"]["total"], int(row["total_parameters"]))
                self.assertEqual(item["registered"]["trainable"], int(row["trainable_parameters"]))
                self.assertLessEqual(item["used"]["total"], item["registered"]["total"])
                for group in ("registered", "used"):
                    counts = item[group]
                    self.assertEqual(counts["trainable"] + counts["frozen"], counts["total"])
        self.assertEqual(profile["supported_flops"], sum(profile["flops_by_operator"].values()))
        cfg = profile["configuration"]
        self.assertEqual(profile["modules"]["fiu.encoder"]["calls"], 2 * cfg["iterations"])
        self.assertEqual(cfg["prior_blocks"], [2, 5, 8, 11])
        self.assertEqual(cfg["retained_block_count"], 12)
        self.assertEqual(cfg["stereo_repeats"], [4, 7, 7, 10, 19, 25])
        for i in range(4):
            key = "depth_prior.model.depth_head."
            resized = profile["tensor_shapes"][f"{key}resize_layers.{i}"]
            projected = profile["tensor_shapes"][f"{key}scratch.layer{i+1}_rn"]
            self.assertEqual(resized[2:], projected[2:])
            self.assertEqual(projected[1], 64)
        self.assertEqual(profile["modules"]["depth_prior"]["registered"]["trainable"], 0)

    def test_shallow_profile(self):
        path = RESULTS / "reference_impl" / "vits_shallow.json"
        profile = json.loads(path.read_text(encoding="utf-8"))
        cfg = profile["configuration"]
        self.assertEqual(cfg["stereo_repeats"], [1] * 6)
        self.assertEqual(cfg["gem_weights"], "real")
        self.assertEqual(cfg["prior_blocks"], list(range(4)))
        self.assertEqual(cfg["retained_block_count"], 4)
        self.assertEqual(profile["registered"], {"total": 36699629, "trainable": 24160364, "frozen": 12539265})
        self.assertEqual(profile["supported_flops"], sum(profile["flops_by_operator"].values()))

    def test_active_vit_counts_against_cpu_and_block_shapes(self):
        folder = RESULTS / "reference_impl"
        with (folder / "vit_active.csv").open(encoding="utf-8", newline="") as stream:
            published = list(csv.DictReader(stream))
        self.assertEqual([row["encoder"] for row in published], ["vits", "vitb", "vitl"])
        for row, dim, dpt_dim, depth in zip(published, [384, 768, 1024], [64, 128, 256], [12, 12, 24]):
            trace = trace_vit(row["encoder"])
            self.assertEqual({k: str(v) for k, v in trace.items()}, row)
            block = 12 * dim ** 2 + 15 * dim
            self.assertEqual(trace["tapped_blocks_active"], 4 * block)
            self.assertEqual(trace["preceding_blocks_active"], (depth - 4) * block)
            self.assertEqual(trace["vit_active"], depth * block + 1962 * dim)
            self.assertEqual(trace["vit_registered"] - trace["vit_active"], dim)
            self.assertEqual(trace["prior_active"], trace["vit_active"] + trace["dpt_active"])
            self.assertEqual(trace["prior_registered"] - trace["prior_active"], dim + 18 * dpt_dim ** 2 + 2 * dpt_dim)
        for path in ("vits_profile.json", "vits_shallow.json"):
            cpu = json.loads((folder / path).read_text(encoding="utf-8"))
            traced = trace_vit("vits", cpu["configuration"]["prior_blocks"])
            self.assertEqual(traced, cpu["active_prior"])
            self.assertEqual(traced["prior_active"], cpu["modules"]["depth_prior"]["used"]["total"])
