# Model card

## Status

No trained weights are committed to this repository. The operator must choose and document a
specific lightweight YOLO checkpoint before producing benchmark or accuracy claims.

## Intended use

Object detection and short-lived tracking experiments with open, non-sensitive media. The initial
comparison focuses on latency, confidence distribution and operational observability on Apple
Silicon.

## Out of scope

- Face recognition, biometric classification or identity inference.
- Surveillance decisions about individuals.
- Safety-critical or fully automated decisions.
- Production use without dataset-specific evaluation.

## Evaluation required

Record checkpoint, license, dataset, class-level precision/recall, mAP, latency distribution,
hardware, runtime, image size and confidence threshold. A local latency result is not a general
performance claim.

