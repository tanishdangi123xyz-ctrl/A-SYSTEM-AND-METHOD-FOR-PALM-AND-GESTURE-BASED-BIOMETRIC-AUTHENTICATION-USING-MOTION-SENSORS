"""
core/PKSampler.py
---------------
P-K Balanced Batch Sampler for Metric / Contrastive Learning (SupCon).

Ensures every batch contains exactly P identities and K samples per identity,
guaranteeing positive pairs for every subject in every batch.
"""

from typing import List, Iterator
import torch
from torch.utils.data import Sampler


class PKSampler(Sampler[List[int]]):
    """
    Yields batches of P identities x K samples each (batch size = P * K).

    Parameters
    ----------
    labels : list of int
        Full list of identity labels for the dataset in matching index order
        (provided directly by PalmVeinDataset.labels).
    P : int, default 8
        Number of distinct identities to pick per batch.
    K : int, default 4
        Number of sample images to pick per identity.
    batches_per_epoch : int, default 50
        Number of batches to generate per training epoch.
    """

    def __init__(
        self,
        labels: List[int],
        P: int = 12,
        K: int = 4,
        batches_per_epoch: int = 30,
    ):
        self.P = P
        self.K = K
        self.batches_per_epoch = batches_per_epoch

        # Group dataset indices by their identity label
        self.index_by_label = {}
        for idx, lab in enumerate(labels):
            self.index_by_label.setdefault(int(lab), []).append(idx)

        self.all_labels = list(self.index_by_label.keys())
        if len(self.all_labels) < P:
            raise ValueError(
                f"P={P} identities requested per batch, but only "
                f"{len(self.all_labels)} identities exist in the provided dataset."
            )

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.batches_per_epoch):
            batch: List[int] = []
            # Randomly select P distinct identities
            chosen_label_indices = torch.randperm(len(self.all_labels))[: self.P]
            for li in chosen_label_indices:
                pool = self.index_by_label[self.all_labels[li]]
                if len(pool) >= self.K:
                    # Sample K images without replacement
                    picks = torch.randperm(len(pool))[: self.K]
                else:
                    # Fewer than K images -> sample with replacement
                    picks = torch.randint(len(pool), (self.K,))
                batch.extend(pool[i] for i in picks.tolist())
            yield batch

    def __len__(self) -> int:
        return self.batches_per_epoch

