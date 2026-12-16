"""
Column-aware reading order (used for the receipts dataset only).

A PDF page may hold several receipts side by side. Reading line-by-line across
the whole page interleaves them, which no human/VLM would do. We find vertical
white gutters in the x-projection of all text boxes and read column by column.
Single-column pages come out unchanged.
"""
from __future__ import annotations


def assign_columns(x_intervals: list[tuple[float, float]], page_width: float,
                   min_gutter_frac: float = 0.04, min_boxes: int = 3) -> list[int]:
    """x_intervals: [(x1, x2), ...]  ->  column index per interval (0-based)."""
    n = len(x_intervals)
    if n < 2 * min_boxes:
        return [0] * n
    # merge overlapping x ranges -> covered segments
    segs: list[list[float]] = []
    for x1, x2 in sorted(x_intervals):
        if segs and x1 <= segs[-1][1]:
            segs[-1][1] = max(segs[-1][1], x2)
        else:
            segs.append([x1, x2])
    # segments separated by a wide gutter start a new column
    cols = [[segs[0][0], segs[0][1]]]
    for s in segs[1:]:
        if s[0] - cols[-1][1] >= min_gutter_frac * page_width:
            cols.append([s[0], s[1]])
        else:
            cols[-1][1] = s[1]
    if len(cols) == 1:
        return [0] * n
    labels = []
    for x1, x2 in x_intervals:
        xc = (x1 + x2) / 2
        labels.append(next(i for i, c in enumerate(cols) if c[0] <= xc <= c[1]))
    counts = [labels.count(i) for i in range(len(cols))]
    if min(counts) < min_boxes:          # stray marks, not a real column
        return [0] * n
    return labels


def reorder_records_by_column(records: list[dict], page_width: float) -> list[dict]:
    """records need 'bbox' = [x, y, w, h]. Returns records re-numbered in
    column-major reading order."""
    with_box = [r for r in records if r.get("bbox")]
    if len(with_box) != len(records) or not records:
        return records
    cols = assign_columns([(r["bbox"][0], r["bbox"][0] + r["bbox"][2]) for r in records],
                          page_width)
    order = sorted(range(len(records)),
                   key=lambda i: (cols[i], records[i]["bbox"][1], records[i]["bbox"][0]))
    out = []
    for new_idx, i in enumerate(order, 1):
        rec = dict(records[i])
        rec["column"] = cols[i]
        rec["region"] = new_idx
        out.append(rec)
    return out