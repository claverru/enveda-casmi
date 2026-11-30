import numpy as np
import torch

REFERENCE_CHUNK = 16384
QUERY_CHUNK = 8192
HALF_EXACT_BITS = 2048


def matmul_dtype(device: torch.device) -> torch.dtype:
    return torch.float16 if device.type == "cuda" else torch.float32


def unpacked(
    fingerprints: np.ndarray, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    packed = torch.from_numpy(np.ascontiguousarray(fingerprints)).to(device)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(1).to(dtype)


@torch.inference_mode()
def nearest_similarity(
    queries: np.ndarray, references: np.ndarray, device: torch.device
) -> np.ndarray:
    dtype = matmul_dtype(device)
    found = []
    for begin in range(0, len(queries), QUERY_CHUNK):
        asked = unpacked(queries[begin : begin + QUERY_CHUNK], device, dtype)
        asked_counts = asked.sum(dim=1, keepdim=True, dtype=torch.float64)
        if dtype == torch.float16 and asked_counts.max() > HALF_EXACT_BITS:
            raise ValueError(f"a query sets more than {HALF_EXACT_BITS} bits")
        nearest = torch.zeros(len(asked), device=device, dtype=torch.float64)
        for start in range(0, len(references), REFERENCE_CHUNK):
            chunk = unpacked(references[start : start + REFERENCE_CHUNK], device, dtype)
            shared = (asked @ chunk.T).double()
            union = asked_counts + chunk.sum(dim=1, dtype=torch.float64) - shared
            ratio = shared / union.clamp(min=1)
            nearest = torch.maximum(nearest, ratio.amax(dim=1))
        found.append(nearest.float().cpu().numpy())
    return np.concatenate(found) if found else np.zeros(0, np.float32)
