# Reference implementation parameter counts

[ViT-S module counts](vits_parameters.csv) come from the repository's `--architecture r7` model with three 128-channel ConvGRUs, GEM, GAM, FIU and the complete frozen Depth Anything V2 Small encoder and prediction head. The count includes 125,990,093 parameters in total and 24,823,916 trainable parameters. Each row counts a top-level PyTorch child. The total counts each model parameter once.

The prior SHA-256 is `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`. Run from the project root after installing ViT-S.

```powershell
python -m scripts.run_record --encoder vits --prior checkpoints/depth_anything_v2/depth_anything_v2_vits.pth --output out/vits_parameters.csv
```

Training and inference also save the counts for the specific instantiated modules in `run.json`. The [paper's Table 11](../r7/11_backbones.csv) describes its configurations with selected prior components.
