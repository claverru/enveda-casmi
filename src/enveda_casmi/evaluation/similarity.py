import numpy as np
import torch

REFERENCE_CHUNK = 16384


def unpacked(fingerprints: np.ndarray, device: torch.device) -> torch.Tensor:
    packed = torch.from_numpy(np.ascontiguousarray(fingerprints)).to(device)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(1).float()


@torch.inference_mode()
def nearest_similarity(
    queries: np.ndarray, references: np.ndarray, device: torch.device
) -> np.ndarray:
    asked = unpacked(queries, device)
    asked_counts = asked.sum(dim=1, keepdim=True).double()
    nearest = torch.zeros(len(asked), device=device, dtype=torch.float64)
    for start in range(0, len(references), REFERENCE_CHUNK):
        chunk = unpacked(references[start : start + REFERENCE_CHUNK], device)
        shared = (asked @ chunk.T).double()
        union = asked_counts + chunk.sum(dim=1).double() - shared
        ratio = shared / union.clamp(min=1)
        nearest = torch.maximum(nearest, ratio.amax(dim=1))
    return nearest.float().cpu().numpy()
