from __future__ import annotations
import torch
from torch.utils.data import Sampler


class EpochRandomSampler(Sampler[int]):
    """Deterministic random sampler keyed by base seed and epoch.

    The sample order for a given epoch is identical whether training is
    continuous or resumed from a checkpoint.
    """
    def __init__(self, data_source, base_seed: int):
        self.data_source = data_source
        self.base_seed = int(base_seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.base_seed + self.epoch)
        yield from torch.randperm(len(self.data_source), generator=generator).tolist()

    def __len__(self) -> int:
        return len(self.data_source)
