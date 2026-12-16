# DERMA-AI Source Code

Research project: Uncertainty-Aware Skin-Lesion Segmentation Using Deep Learning.

## Source modules

- skin_lesion_augmentation.py
- skin_lesion_dataset.py
- baseline_unet.py
- segmentation_losses.py
- optimizer_scheduler_factory.py
- checkpoint_manager.py
- training_logger.py
- training_engine.py
- segmentation_batch_adapter.py
- resumable_training_runner.py
- attention_gate.py
- attention_unet.py
- resnet34_attention_unet.py
- resnet34_attention_unet_v2.py
- resnet34_pretrained_loader.py

## Dependencies

- Python
- PyTorch
- torchvision
- NumPy
- OpenCV
- Albumentations

Install compatible versions of the dependencies for your environment.

## Notes

The source files are preserved under their original filenames.
The pretrained loader included here is the Phase 8.38.6 version.
The alternative Phase 8.38.7 loader remains in the original project archive.

Python syntax checks do not guarantee full runtime or training reproducibility.
Dataset paths, pretrained weights, checkpoints, and environment configuration
must be supplied separately.

This package does not include datasets or model checkpoints.
