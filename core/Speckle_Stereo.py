"""Stereo layers used by TCAStereo, assembled from the local core and nets modules."""

from functools import partial

import torch
from torch import nn

from core.extractor import Feature, MultiBasicEncoder
from core.submodule import BasicConv, BasicConv_IN, Conv2x, Conv2x_IN, FeatureAtt, context_upsample
from core.update import BasicMultiUpdateBlock, LSTMMultiUpdateBlock
from nets.MCCV import Mca_Camp


autocast = partial(torch.autocast, device_type="cuda")


def _down(in_channels, out_channels):
    return nn.Sequential(
        BasicConv(in_channels, out_channels, is_3d=True, kernel_size=3, stride=2, padding=1),
        BasicConv(out_channels, out_channels, is_3d=True, kernel_size=3, padding=1),
    )


def _up(in_channels, out_channels, last=False):
    return BasicConv(in_channels, out_channels, is_3d=True, deconv=True,
                     kernel_size=4, stride=2, padding=1, bn=not last, relu=not last)


def _merge(channels):
    return nn.Sequential(
        BasicConv(channels * 2, channels, is_3d=True, kernel_size=1),
        BasicConv(channels, channels, is_3d=True, kernel_size=3, padding=1),
        BasicConv(channels, channels, is_3d=True, kernel_size=3, padding=1),
    )


class CostAggregation(nn.Module):
    """Condition the 3D cost volume on MCCV features at 1/8, 1/16 and 1/32."""

    def __init__(self):
        super().__init__()
        self.conv1 = _down(8, 16)
        self.conv2 = _down(16, 32)
        self.conv3 = _down(32, 48)
        self.conv3_up = _up(48, 32)
        self.conv2_up = _up(32, 16)
        self.conv1_up = _up(16, 8, last=True)
        self.agg_0 = _merge(32)
        self.agg_1 = _merge(16)
        self.feature_att_8 = FeatureAtt(16, 192)
        self.feature_att_16 = FeatureAtt(32, 448)
        self.feature_att_32 = FeatureAtt(48, 384)
        self.feature_att_up_16 = FeatureAtt(32, 448)
        self.feature_att_up_8 = FeatureAtt(16, 192)

    def forward(self, volume, features):
        _, f8, f16, f32 = features
        x8 = self.feature_att_8(self.conv1(volume), f8)
        x16 = self.feature_att_16(self.conv2(x8), f16)
        x32 = self.feature_att_32(self.conv3(x16), f32)
        y16 = self.agg_0(torch.cat([self.conv3_up(x32), x16], dim=1))
        y16 = self.feature_att_up_16(y16, f16)
        y8 = self.agg_1(torch.cat([self.conv2_up(y16), x8], dim=1))
        return self.conv1_up(self.feature_att_up_8(y8, f8))


def _stem(in_channels, channels, stride):
    return nn.Sequential(
        BasicConv_IN(in_channels, channels, kernel_size=3, stride=stride, padding=1),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.InstanceNorm2d(channels),
        nn.ReLU(),
    )


class SpeckleStereo(nn.Module):
    """Backbone for the training and inference paths defined in TCAStereo.forward."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.shining = args.shining
        if args.max_disp <= 0 or args.max_disp % (16 if self.shining else 32):
            raise ValueError("max_disp must be a positive multiple of 16 (signed) or 32 (unsigned)")
        if args.n_downsample != 2 or args.n_gru_layers not in (1, 2, 3):
            raise ValueError("Use --n-downsample 2 and one to three recurrent levels")
        if args.corr_levels < 1 or args.corr_radius < 0:
            raise ValueError("Use a positive number of correlation levels and a nonnegative radius")
        dims = args.hidden_dims
        self.cnet = MultiBasicEncoder(output_dim=[dims, dims], norm_fn="batch", downsample=args.n_downsample)
        self.r7 = getattr(args, "architecture", "legacy") == "r7"
        update = BasicMultiUpdateBlock if self.r7 else LSTMMultiUpdateBlock
        self.update_block = update(args, hidden_dims=dims)
        self.context_gates = 3 if self.r7 else 4
        self.context_zqr_convs = nn.ModuleList(
            nn.Conv2d(d, self.context_gates * d, 3, padding=1) for d in list(reversed(dims))[:args.n_gru_layers]
        )
        self.feature = Feature(pretrained=getattr(args, "pretrained_backbone", True),
                               repeats=getattr(args, "stereo_repeats", None))
        self.stem_2 = _stem(3, 32, 2)
        self.stem_4 = _stem(32, 128, 2)
        self.spx_4 = _stem(256, 24, 1)
        self.spx_2 = Conv2x_IN(24, 32, deconv=True)
        self.spx = nn.Sequential(nn.ConvTranspose2d(64, 9, 4, stride=2, padding=1))
        self.spx_2_gru = Conv2x(32, 32, deconv=True)
        self.spx_gru = nn.Sequential(nn.ConvTranspose2d(64, 9, 4, stride=2, padding=1))
        self.conv = BasicConv_IN(256, 96, kernel_size=3, padding=1)
        self.desc = nn.Conv2d(96, 96, 1)
        self.corr_stem = BasicConv(8, 8, is_3d=True, kernel_size=3, padding=1)
        self.corr_feature_att = FeatureAtt(8, 256)
        self.mccv = Mca_Camp()
        self.cost_agg = CostAggregation()
        self.classifier = nn.Conv3d(8, 1, 3, padding=1, bias=False)

    def freeze_bn(self):
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def upsample_disp(self, disp, mask_feat_4, stem_2x):
        with autocast(enabled=self.args.mixed_precision):
            logits = self.spx_gru(self.spx_2_gru(mask_feat_4, stem_2x))
            return context_upsample(disp * 4, logits.softmax(dim=1)).unsqueeze(1)
