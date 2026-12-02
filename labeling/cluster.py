from __future__ import annotations

import numpy

MATCH_TOLERANCE = 1e-6


def group_reference(vectors: numpy.ndarray, threshold: float) -> numpy.ndarray:
    if not -1.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be a cosine similarity in [-1, 1], got {threshold}")

    count = vectors.shape[0]
    ids = numpy.full(count, -1, dtype=numpy.int64)
    leaders = 0
    for index in range(count):
        if ids[index] >= 0:
            continue
        ids[index] = leaders
        similarity = vectors @ vectors[index]
        ids[(similarity >= threshold - MATCH_TOLERANCE) & (ids < 0)] = leaders
        leaders += 1
    return ids


def group(
    vectors: numpy.ndarray,
    threshold: float,
    *,
    chunk_size: int = 2048,
    leader_tile: int = 65536,
    device: str | None = None,
) -> numpy.ndarray:
    if not -1.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be a cosine similarity in [-1, 1], got {threshold}")

    count = vectors.shape[0]
    ids = numpy.full(count, -1, dtype=numpy.int64)
    leader_rows: list[int] = []

    if device is not None:
        import torch

        v_device = torch.as_tensor(vectors, device=device)

    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        block_size = stop - start
        block = vectors[start:stop]
        block_device = v_device[start:stop] if device is not None else None
        taken = numpy.full(block_size, -1, dtype=numpy.int64)

        for tile_start in range(0, len(leader_rows), leader_tile):
            tile_rows = leader_rows[tile_start : tile_start + leader_tile]
            if device is not None:
                sims = block_device @ v_device[tile_rows].T
                hit = sims >= threshold - MATCH_TOLERANCE
                any_hit = hit.any(dim=1).cpu().numpy()
                first = torch.argmax(hit.to(torch.uint8), dim=1).cpu().numpy()
            else:
                sims = block @ vectors[tile_rows].T
                hit = sims >= threshold - MATCH_TOLERANCE
                any_hit = hit.any(axis=1)
                first = numpy.argmax(hit, axis=1)
            fresh = (taken < 0) & any_hit
            taken[fresh] = first[fresh] + tile_start
            if (taken >= 0).all():
                break

        for local in range(block_size):
            if taken[local] >= 0:
                continue
            taken[local] = len(leader_rows)
            leader_rows.append(start + local)
            sims = block[local:] @ block[local]
            close = (sims >= threshold - MATCH_TOLERANCE) & (taken[local:] < 0)
            taken[local:][close] = len(leader_rows) - 1

        ids[start:stop] = taken

    return ids
