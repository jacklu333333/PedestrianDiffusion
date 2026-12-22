from .constants import DATASET_DICT, INV_DATASET_DICT


def __getattr__(name):
    if name == "odomDataModule":
        from .datamodule import odomDataModule

        return odomDataModule
    if name in ("SequenceWindowDataset", "build_ridi", "build_ronin"):
        from . import official

        return getattr(official, name)
    raise AttributeError(name)
