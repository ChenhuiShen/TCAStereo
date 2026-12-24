"""Offline tests for verified MoCha-Stereo initialization."""

from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from baselines.weights import WEIGHTS
from scripts.initialize_stereo import MCCV, load_mocha_initialization


class TinyStereo(nn.Module):
    def __init__(self, r7=True):
        super().__init__()
        self.r7 = r7
        self.feature = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)).requires_grad_(False)
        self.mccv = nn.ModuleDict({k.split(".")[1]: nn.Conv2d(2, 1, 1, bias=False) for k in MCCV})
        self.update_block = nn.Linear(2, 2)
        self.context_zqr_convs = nn.Linear(2, 2)
        self.gem = nn.Linear(2, 2)
        self.fiu = nn.Linear(2, 2)
        self.depth_prior = nn.Linear(2, 2).requires_grad_(False)


def source_for(model):
    params = {"module." + k: torch.ones_like(v) for k, v in model.state_dict().items()}
    for k in MCCV:
        params["module." + k] = torch.tensor([1., 2., 3., 4.]).reshape(1, 4, 1, 1)
    params["module.feature.99.weight"] = torch.ones(2)
    params["module.REMP.conv.weight"] = torch.ones(2)
    return params


def initialize(model, source, corrupt=False):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "mocha.pth"
        torch.save(source, path)
        digest = sha256(path.read_bytes()).hexdigest()
        if corrupt:
            path.write_bytes(b"invalid checkpoint")
        with patch.dict(WEIGHTS, {"mocha": (path.name, "", digest)}):
            return load_mocha_initialization(model, path)


class InitializationTests(unittest.TestCase):
    def test_r7_and_legacy_transfers(self):
        for r7 in (True, False):
            model = TinyStereo(r7)
            source = source_for(model)
            if r7:
                source["module.context_zqr_convs.weight"] = torch.ones(4, 2)
                del source["module.update_block.weight"]
            before = {k: v.clone() for k, v in model.state_dict().items()}
            info = initialize(model, source)
            self.assertEqual(info["frozen_feature_parameters"], 10)
            self.assertEqual(info["folded_mccv"], list(MCCV))
            for k, value in model.state_dict().items():
                if k in MCCV:
                    torch.testing.assert_close(value.flatten(), torch.tensor([4., 6.]))
                elif k.startswith(("gem.", "fiu.", "depth_prior.")) or (
                        r7 and k.startswith(("update_block.", "context_zqr_convs."))):
                    torch.testing.assert_close(value, before[k])
                else:
                    torch.testing.assert_close(value, torch.ones_like(value))

    def test_reject_invalid_source_before_modifying_target(self):
        for key, change, message in (
                ("module.feature.0.weight", None, "Missing"),
                ("module.feature.1.running_mean", None, "Missing"),
                ("module.mccv.sw_8x.weight", torch.ones(1, 3, 1, 1), "two equal"),
                ("module.mccv.sw_16x.weight", torch.ones(2, 4, 1, 1), "Incompatible"),
                ("module.feature.1.weight", torch.ones(2).double(), "Incompatible")):
            model = TinyStereo()
            before = {k: v.clone() for k, v in model.state_dict().items()}
            source = source_for(model)
            source[key] = change
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                initialize(model, source)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, before[name])

    def test_digest_checked_before_loading(self):
        model = TinyStereo()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            initialize(model, source_for(model), corrupt=True)
