# TODO

Remove items from here when completed.

## DALES 
- Normalize or construct features from `return_number` and `number_of_returns`, e.g. max-abs scaling or an `x` feature tensor with height-above-ground/relative-z features.
- Decide between raw label ids `0..8` with `ignore_index=0` and remapped `1..8 -> 0..7` with `-1` for unknown, and adapt evaluation/checkpoint handling accordingly.
- Add overlap weighting, prediction voting, and reprojection helpers for stitching chunks back to full-resolution tiles; `min_points > 0` can still drop sparse chunks/points.
- Add subsampling, fixed point budgets per block, and class-balanced sampling/weights.
- Reduce preprocessing memory with lazy per-tile loading, streaming/chunked LAS reads, spatial indexing, or per-tile/per-sample caches.
- Add a helper to scatter/vote chunk predictions and compute official full-resolution metrics (ignoring `-1`).
