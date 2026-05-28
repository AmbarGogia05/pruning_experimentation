"""
Stub detection metric plugin. Replace with your COCO / mAP implementation.

YAML (task: detection):
  eval:
    metrics:
      - metrics.template_coco_map
"""


def compute(model, val_loader, device, cfg) -> dict:
    # TODO: run detector, accumulate predictions, compute mAP with pycocotools or internal eval.
    return {
        "mAP": 0.0,
        "mAP_50": 0.0,
        "note": "stub — implement metrics.template_coco_map.compute",
    }
