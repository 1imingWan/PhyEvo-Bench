# Model Weights

Official checkpoints for the predictive models evaluated on PhyEvo-Bench.

| Model | Checkpoint / variant | Official download |
| --- | --- | --- |
| DDLP | ObjectDynamicsDLP, OBJ3D-128: `obj3d128_ddlp.pth` | [MEGA](https://mega.nz/file/QcsRSQRD#-jCBXhIIKs__6Zys8eBLo8f75WQfDhP0LcPLuRgy5p8) · [Project](https://github.com/taldatech/ddlp) |
| G-SWM | OBJ3D: `obj3d.pth` | [Google Drive](https://drive.google.com/file/d/1Fo7BDbuslX7t0Ak8alkK__R9DJwK_QWj/view) · [Project](https://github.com/zhixuan-lin/G-SWM) |
| OCVP-Seq | OBJ3D: `savi_obj3d.pth` + `OCVPSeq_obj3d.pth` | [Obj3D.zip](https://www.dropbox.com/s/luuzfmo3v2ka2kb/Obj3D.zip?dl=1) · [Official download script](https://github.com/AIS-Bonn/OCVP-object-centric-video-prediction/blob/master/download_pretrained.sh) |
| SAVi + Transformer | OBJ3D: `savi_obj3d.pth` + `transformer_obj3d.pth` | [Obj3D.zip](https://www.dropbox.com/s/luuzfmo3v2ka2kb/Obj3D.zip?dl=1) · [Project](https://github.com/AIS-Bonn/OCVP-object-centric-video-prediction) |
| SlotFormer | OBJ3D: `savi_obj3d_params/model_40.pth` + `slotformer_obj3d_params/model_200.pth` | [Google Drive — pretrained.zip](https://drive.google.com/drive/folders/15y21miKZsAVHOSQEZLbUBWRrsZzcd5QW) · [Official instructions](https://github.com/pairlab/SlotFormer/blob/master/docs/benchmark.md) |
| V-JEPA 2 (ViT-G) | ViT-g/16, FPC64, 256px: `original/model.pth` | [Hugging Face](https://huggingface.co/facebook/vjepa2-vitg-fpc64-256/tree/main/original) |
| V-JEPA 2 (ViT-L) | ViT-L/16, FPC64, 256px: `original/model.pth` | [Hugging Face](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/main/original) |
| VideoMAE-V2 | ViT-g/14 hybrid: `vit_g_hybrid_pt_1200e.pth` | [Hugging Face](https://huggingface.co/OpenGVLab/VideoMAE2/blob/main/mae-g/vit_g_hybrid_pt_1200e.pth) |
| DINO-Foresight | `dinof_highres.ckpt`, DINOv2 ViT-B/14 with registers, and `dinov2_pca_448_l[2_5_8_11]_1152.pth` | [Forecast checkpoint and PCA](https://huggingface.co/Sta8is/DINO-Foresight/tree/main) · [DINOv2 backbone](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth) |

## Quick-start checkpoint paths

For DDLP and G-SWM, place the downloaded files at these paths relative to the repository root. Model configurations are included.

| Model | Destination |
| --- | --- |
| DDLP | `predictive_models/ddlp/checkpoints/diffuse-ddlp-obj3d128/obj3d128_ddlp.pth` |
| G-SWM | `predictive_models/G-SWM/pretrained/obj3d.pth` |

[Back to Quick Start](../README.md#quick-start)
