# Regional eyes/mouth heads — experimental

Three small trained heads (69,317 bytes each), seeds 42/43/44, used together by
`configs/models/regional-ensemble-v1.json`. Only the heads and train-only feature
normalization buffers are included; no source images, video, frame embeddings or
Xception encoder weights are included here. Files are PyTorch checkpoints loaded
with `weights_only=True` and SHA256 verification.

| File | SHA256 |
|---|---|
| both-seed42.pt | 9f568609561f9e357e794a6379a0b3a2cd9da350b7817302b3915ec563991eff |
| both-seed43.pt | c77a79baed61cc8e3a92699d38151a582af8aefed461fd1fc7dee480e7de91da |
| both-seed44.pt | a94cbf4f4a9bdc01ab97e44a77832c3fc87d10c77e7c52fd2d843cd848457661 |

Training: 18 custom videos / 289 crops; validation: 10 videos / 148 crops.
Individual validation results: 7/10, 6/10, 7/10 at binary threshold 0.5, on an
already observed development set. These are not independent-test results or
ensemble accuracy. Scores have not been calibrated. Dataset labels derive from
user-attested originals and the face-swap generation process.

Requires the exact frozen Xception encoder documented in
`backend/models/README.md`, including its upstream CC BY-NC 4.0 terms. Including
these heads does not grant rights to upstream weights, datasets or commercial
deployment. See `docs/COMPONENT_DEVELOPMENT.md`,
`docs/VIDEO_PREDICTION_TIMESTAMPS.md` and `docs/TRAINING_RESULTS.md`.
