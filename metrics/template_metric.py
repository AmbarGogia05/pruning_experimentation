"""Optional extra metric for custom_metrics in YAML eval.custom_metrics."""


def compute(model, val_loader, device, cfg) -> dict:
    return {"example": 0.0}
