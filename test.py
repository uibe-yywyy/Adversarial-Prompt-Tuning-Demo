from datasets.caltech101 import *
from dassl.config import get_cfg_default


dataset_config_file = 'configs/datasets/caltech101.yaml'
cfg = get_cfg_default()
cfg.merge_from_file(dataset_config_file)
cfg.DATASET.SUBSAMPLE_CLASSES = "all"

print(cfg.DATASET.NUM_SHOTS)
cfg.DATASET.NUM_SHOTS = 1

dataset = Caltech101(cfg)

# 获取 train, val, test 数据
train_data = dataset.train_x
val_data = dataset.val
test_data = dataset.test

print(len(train_data))
print(len(val_data))
print(len(test_data))