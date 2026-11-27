# Face detector

Run `python -m backend.preprocess_cli download-model` from the repository root.
The service never downloads files during inference.

- Detector: OpenCV Zoo YuNet, `face_detection_yunet_2023mar.onnx`, CPU.
- Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- SHA256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- License: MIT; see the upstream model directory's LICENSE.
- Weights are ignored by Git; use the checksum-verified downloader.
- This detects faces. It is not the Xception deepfake classifier/checkpoint.

## Xception deepfake classifier (T06)

Run `python -m backend.predict_cli download-model` to download the separate
DeepfakeBench v1.0.1 `xception_best.pth` checkpoint (FaceForensics++ c23).
SHA256: `dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47`.
Size: 87,763,531 bytes. State dict is loaded strictly with `weights_only=True`.
Weights are ignored by Git. See `docs/T06_HANDOFF.md` for the 256×256 tensor
contract and CC BY-NC 4.0 licensing; commercial use requires appropriate permission.
