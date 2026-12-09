"""Debug-only per-Gaussian lineage: who each Gaussian is, when and from whom it was born.

GaussianModel keeps the Gaussians as rows of tensors whose order changes on
every densify/prune step, so a row index does not identify a Gaussian across
iterations. `GaussianLineage` keeps, row-aligned with the model:

    id          int64  unique, never reused (0..N0-1 for the initial cloud)
    parent      int64  id of the Gaussian it was cloned / split from, -1 if none
    birth_iter  int64  training iteration at which the row was created
    kind        int8   KIND_INIT / KIND_CLONE / KIND_SPLIT / KIND_NEW
    sem_birth   float32 semantic probability (get_sem) at creation

The model calls `append` from densification_postfix and `keep` from
prune_points, so the arrays stay aligned with the model rows. `save` writes
them, together with the current probabilities, to an .npz next to the PLY;
rows in the .npz are in the same order as the vertices in that PLY.

A checkpoint resume is not supported: tracking (re)starts at the resume
iteration with every Gaussian marked KIND_INIT.
"""
import numpy as np
import torch

KIND_INIT, KIND_CLONE, KIND_SPLIT, KIND_NEW = 0, 1, 2, 3
KIND_NAMES = {KIND_INIT: "init", KIND_CLONE: "clone", KIND_SPLIT: "split", KIND_NEW: "new"}
LINEAGE_FILENAME = "lineage.npz"


class GaussianLineage:
    """Row-aligned lineage arrays for the Gaussians of one GaussianModel (see module docstring)."""

    def __init__(self, n, iteration, sem_prob):
        """Start tracking N existing Gaussians.

        Args:
            n: number of Gaussians currently in the model.
            iteration: iteration recorded as their birth.
            sem_prob: (N,) tensor of their semantic probabilities, or None.
        """
        dev = "cuda"
        self.iteration = int(iteration)
        self.next_id = int(n)
        self.id = torch.arange(n, dtype=torch.int64, device=dev)
        self.parent = torch.full((n,), -1, dtype=torch.int64, device=dev)
        self.birth_iter = torch.full((n,), self.iteration, dtype=torch.int64, device=dev)
        self.kind = torch.full((n,), KIND_INIT, dtype=torch.int8, device=dev)
        self.sem_birth = self._sem(sem_prob, n)

    @staticmethod
    def _sem(sem_prob, n):
        """Detached float32 copy of the probabilities, NaN when the model has no semantic field."""
        if sem_prob is None:
            return torch.full((n,), float("nan"), dtype=torch.float32, device="cuda")
        return sem_prob.detach().reshape(-1).float().clone()

    def __len__(self):
        return int(self.id.shape[0])

    def append(self, m, parent_index, kind, sem_prob):
        """Register M new rows appended at the end of the model.

        Args:
            m: number of new rows.
            parent_index: (M,) row indices (into the arrays BEFORE the append)
                of each new row's parent, or None for parentless rows.
            kind: KIND_CLONE / KIND_SPLIT / KIND_NEW.
            sem_prob: (M,) semantic probabilities of the new rows, or None.
        """
        m = int(m)
        dev = self.id.device
        if parent_index is None:
            parent = torch.full((m,), -1, dtype=torch.int64, device=dev)
        else:
            parent_index = parent_index.to(dev).long().reshape(-1)
            if parent_index.shape[0] != m:
                raise ValueError("parent_index has {} rows, expected {}".format(parent_index.shape[0], m))
            parent = self.id[parent_index]
        self.id = torch.cat((self.id, torch.arange(self.next_id, self.next_id + m, dtype=torch.int64, device=dev)))
        self.next_id += m
        self.parent = torch.cat((self.parent, parent))
        self.birth_iter = torch.cat((self.birth_iter, torch.full((m,), self.iteration, dtype=torch.int64, device=dev)))
        self.kind = torch.cat((self.kind, torch.full((m,), int(kind), dtype=torch.int8, device=dev)))
        self.sem_birth = torch.cat((self.sem_birth, self._sem(sem_prob, m)))

    def keep(self, keep_mask):
        """Drop the rows where keep_mask is False (mirrors GaussianModel.prune_points)."""
        keep_mask = keep_mask.to(self.id.device)
        if keep_mask.shape[0] != len(self):
            raise ValueError("keep_mask has {} rows, lineage has {}".format(keep_mask.shape[0], len(self)))
        for name in ("id", "parent", "birth_iter", "kind", "sem_birth"):
            setattr(self, name, getattr(self, name)[keep_mask])

    def save(self, path, sem_prob, saved_iteration):
        """Write the arrays, the current probabilities (`sem_now`) and the training
        iteration of the save (`saved_iteration`) to an .npz at `path`. The stored
        `iteration` is the last iteration that created Gaussians."""
        if sem_prob is not None and sem_prob.reshape(-1).shape[0] != len(self):
            raise ValueError("sem_prob has {} rows, lineage has {}".format(sem_prob.reshape(-1).shape[0], len(self)))
        np.savez(path,
                 id=self.id.cpu().numpy(), parent=self.parent.cpu().numpy(),
                 birth_iter=self.birth_iter.cpu().numpy(), kind=self.kind.cpu().numpy(),
                 sem_birth=self.sem_birth.cpu().numpy(),
                 sem_now=self._sem(sem_prob, len(self)).cpu().numpy(),
                 iteration=np.int64(self.iteration), saved_iteration=np.int64(saved_iteration))


def load_lineage(path):
    """Read a lineage .npz written by GaussianLineage.save into a dict of numpy arrays."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
