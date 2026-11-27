# Face detector

Run `python -m backend.preprocess_cli download-model` from the repository root.
The service never downloads files during inference.

- Detector: OpenCV Zoo YuNet, `face_detection_yunet_2023mar.onnx`, CPU.
- Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- SHA256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- License: MIT; see the upstream model directory's LICENSE.
- Weights are ignored by Git; use the checksum-verified downloader.
- This detects faces. It is not the Xception deepfake classifier/checkpoint.
