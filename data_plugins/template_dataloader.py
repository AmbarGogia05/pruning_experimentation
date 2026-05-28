"""
Copy and implement for your dataset.

For standard folder layouts, use data_plugins.imagefolder instead.

YAML:
  data:
    plugin: data_plugins.my_dataset
"""


def get_dataloaders(cfg):
    raise NotImplementedError("Return (train_loader, val_loader, meta dict with num_classes)")
