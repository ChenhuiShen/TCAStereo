# Third-party notices

## Depth Anything V2

- Source: https://github.com/DepthAnything/Depth-Anything-V2
- Vendored commit: `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf`
- Source license: see `third_party/Depth-Anything-V2/LICENSE`
- Model weights: ViT-S is Apache-2.0; ViT-B/ViT-L/ViT-G weights are CC-BY-NC-4.0 according to the upstream project.

No Depth Anything V2 model weights are stored in this repository.

## Optional stereo baselines

Git submodules pin the following upstream implementations. Consult each project for its source and model terms.

| Implementation | Submodule revision | Checkpoint source |
| --- | --- | --- |
| [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) | [6e93ed2](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506) | [Scene Flow](https://drive.google.com/drive/folders/1booUFYEXmsdombVuglatP0nZXb5qI89J) |
| [IGEV-Stereo](https://github.com/gangweix/IGEV) | [4a3d937](https://github.com/gangweix/IGEV/tree/4a3d937aab788b3ff3ed49b7b5c81340ab46a5eb) | [Scene Flow](https://drive.google.com/file/d/16e9NR_RfzFdYT5mPaGwpjccplCi82C2e/view) |
| [MoCha-Stereo](https://github.com/ZYangChen/MoCha-Stereo) | [78c5889](https://github.com/ZYangChen/MoCha-Stereo/tree/78c5889c467fe31414c9425f1280afc0a8f6c1a0) | [MoCha-Stereo-V1](https://github.com/ZYangChen/MoCha-Stereo/releases/tag/MoCha-Stereo-V1) |
| [Selective-IGEV](https://github.com/Windsrain/Selective-Stereo) | [c39acbf](https://github.com/Windsrain/Selective-Stereo/tree/c39acbfef9fbe36fbc01efa4abeafc62bbe2da36) | [Scene Flow](https://drive.google.com/file/d/1N0VfCFcAwSEPeXdWcrSS0JlNa4xm2gIn/view) |
| [IGEV++](https://github.com/gangweiX/IGEV-plusplus) | [099dec9](https://github.com/gangweiX/IGEV-plusplus/tree/099dec97989780d151700459c682df1cc2c18e88) | [Scene Flow](https://drive.google.com/file/d/1n8tu7eoByY_Xpyox5XJnjJC_bGBM2r4M/view) |
| [DLNR](https://github.com/David-Zhao-1997/High-frequency-Stereo-Matching-Network) | [c10475f](https://github.com/David-Zhao-1997/High-frequency-Stereo-Matching-Network/tree/c10475fe30ff198781ecc7c712c24c781ff05096) | [Scene Flow](https://github.com/David-Zhao-1997/High-frequency-Stereo-Matching-Network/releases/download/v1.0.0/DLNR_SceneFlow.pth) |
| [MC-Stereo](https://github.com/MiaoJieF/MC-Stereo) | [411222c](https://github.com/MiaoJieF/MC-Stereo/tree/411222cd2cdd36e8d6cfdd98e0d145dabf1c12b2) | [Scene Flow](https://drive.google.com/file/d/1jfPeAOvjmyMNNftl1cANQICtvLaYprli/view) |

The setup script downloads the checkpoints separately into `checkpoints/baselines/`. This repository contains their download URLs and verification hashes. BM, SGBM and the local Census and ZNCC implementations use [OpenCV](https://github.com/opencv/opencv) from the Python environment.

## TCAStereo demonstration

The local stereo backbone uses the multi-scale cost aggregation and recurrent architecture of [MoCha-Stereo](https://github.com/ZYangChen/MoCha-Stereo). The demo initializes compatible layers from its Scene Flow weights, adapts three MCCV filters and omits the refinement head. The bundled synthetic checkpoint contains only the local GEM and FIU parameters. The setup script assembles the full demonstration model on the user's machine.
