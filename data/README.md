# Dataset directory

Place your ImageFolder dataset here (or set `data.root` in your experiment YAML to another path):

```
dataset/
  train/<class_name>/
  val/<class_name>/
```

The example config `configs/examples/resnet18_cls.yaml` uses `data.root: data/dataset`.
