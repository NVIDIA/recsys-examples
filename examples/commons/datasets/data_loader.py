import torch
from torch.utils.data import DataLoader


def _identity(batch):
    return batch


def get_data_loader(
    dataset: torch.utils.data.Dataset,
    pin_memory: bool = False,
    *,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
) -> DataLoader:
    """Load batches supplied by the dataset without collating them again."""
    return DataLoader(
        dataset,
        batch_size=None,
        batch_sampler=None,
        pin_memory=pin_memory,
        collate_fn=_identity,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )
