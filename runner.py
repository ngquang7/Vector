#!/usr/bin/env python3
"""
CLI Benchmark Runner for 2D Irregular Polygon Nesting Solvers.

Evaluates any pluggable Python solver across a directory of JSON test cases
(e.g., set_000000.json to set_000999.json) in parallel using ProcessPoolExecutor,
validates placements with Shapely, copies evaluated inputs to results/<solver_stem>/input/,
saves per-case output JSONs to results/<solver_stem>/output/, saves an aggregated
benchmark_summary.json inside results/<solver_stem>/, and prints a formatted
console summary report.

Usage:
    python benchmark_runner.py \
        --solver path/to/solve-lattice.py \
        --dataset path/to/dataset \
        --time-limit 10 \
        --workers 8
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType 
from shapely.geometry import Point, Polygon
from typing import Any, Callable, Dict, List, Optional, Tuple

import importlib.util

try:
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: 'shapely' is required. Install it with: pip install shapely"
    ) from exc


DEFAULT_SHEET_L = 6000.0
DEFAULT_SHEET_W = 1500.0
DEFAULT_GAP = 1.0
DEFAULT_EPS = 1e-6

# Per-worker cached solver callable (initialized once per worker process)
_WORKER_SOLVE_FN: Optional[Callable[..., Any]] = None
_WORKER_ACCEPTS_TIME_LIMIT: bool = False


def load_solver_module(solver_path: Path) -> ModuleType:
    """Dynamically load a Python solver file (including hyphenated filenames)."""
    resolved = solver_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Solver file not found: {resolved}")

    solver_dir = str(resolved.parent)
    if solver_dir not in sys.path:
        sys.path.insert(0, solver_dir)

    safe_name = re.sub(r"[^0-9a-zA-Z_]", "_", resolved.stem)
    module_name = f"nesting_solver_{safe_name}"

    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for solver: {resolved}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def get_solver_callable(solver_path: Path) -> Tuple[Callable[..., Any], bool]:
    """Load solver module and return (solve_fn, accepts_time_limit)."""
    module = load_solver_module(solver_path)
    solve_fn = getattr(module, "solve", None)
    if solve_fn is None or not callable(solve_fn):
        raise AttributeError(
            f"Solver '{solver_path}' must define a callable 'solve(data, time_limit=...)' function."
        )

    sig = inspect.signature(solve_fn)
    params = list(sig.parameters.values())
    accepts_time_limit = any(
        p.name == "time_limit" or p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params
    ) or (
        len(params) >= 2
        and params[1].kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    return solve_fn, accepts_time_limit


def _init_worker(solver_path_str: str) -> None:
    """Initialize solver once per ProcessPoolExecutor worker."""
    global _WORKER_SOLVE_FN, _WORKER_ACCEPTS_TIME_LIMIT
    _WORKER_SOLVE_FN, _WORKER_ACCEPTS_TIME_LIMIT = get_solver_callable(
        Path(solver_path_str)
    )


# def _normalize_placements(raw_result: Any) -> List[Dict[str, Any]]:
#     """
#     Auto-adapt solver output into a normalized list of placement dicts:
#       [{"set_id": ..., "piece_id": ..., "vertices": [[x, y], ...]}, ...]
#     """
#     if raw_result is None:
#         return []

#     if isinstance(raw_result, dict):
#         if "placements" not in raw_result:
#             raise ValueError(
#                 "Solver returned a dict without a 'placements' key."
#             )
#         raw_placements = raw_result["placements"]
#     elif isinstance(raw_result, (list, tuple)):
#         raw_placements = raw_result
#     else:
#         raise TypeError(
#             f"Unsupported solver return type '{type(raw_result).__name__}'. "
#             "Expected dict with 'placements' or a list of placement dicts."
#         )

#     if raw_placements is None:
#         return []

#     if not isinstance(raw_placements, (list, tuple)):
#         raise TypeError("'placements' must be a list or tuple.")

#     normalized: List[Dict[str, Any]] = []
#     for idx, item in enumerate(raw_placements):
#         if not isinstance(item, dict):
#             raise TypeError(f"Placement at index {idx} must be a dict.")
#         if "vertices" not in item:
#             raise ValueError(f"Placement at index {idx} is missing 'vertices'.")

#         vertices = [[float(pt[0]), float(pt[1])] for pt in item["vertices"]]
#         entry: Dict[str, Any] = {
#             "set_id": item.get("set_id"),
#             "piece_id": item.get("piece_id"),
#             "vertices": vertices,
#         }
#         normalized.append(entry)

#     return normalized
def _normalize_placements(raw_result: Any) -> List[Dict[str, Any]]:
    """
    Auto-adapt solver output into a normalized list of placement dicts:
      - Polygon: {"set_id": ..., "piece_id": ..., "vertices": [[x, y], ...]}
      - Circle:  {"set_id": ..., "piece_id": ..., "center": [cx, cy]}
    """
    if raw_result is None:
        return []

    if isinstance(raw_result, dict):
        if "placements" not in raw_result:
            raise ValueError(
                "Solver returned a dict without a 'placements' key."
            )
        raw_placements = raw_result["placements"]
    elif isinstance(raw_result, (list, tuple)):
        raw_placements = raw_result
    else:
        raise TypeError(
            f"Unsupported solver return type '{type(raw_result).__name__}'. "
            "Expected dict with 'placements' or a list of placement dicts."
        )

    if raw_placements is None:
        return []

    if not isinstance(raw_placements, (list, tuple)):
        raise TypeError("'placements' must be a list or tuple.")

    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_placements):
        if not isinstance(item, dict):
            raise TypeError(f"Placement at index {idx} must be a dict.")

        if "center" in item and item["center"] is not None:
            c = item["center"]
            if not isinstance(c, (list, tuple)) or len(c) != 2:
                raise ValueError(f"Placement at index {idx} has invalid 'center'.")
            entry: Dict[str, Any] = {
                "set_id": item.get("set_id"),
                "piece_id": item.get("piece_id"),
                "center": [float(c[0]), float(c[1])],
            }
        elif "vertices" in item and item["vertices"] is not None:
            vertices = [[float(pt[0]), float(pt[1])] for pt in item["vertices"]]
            entry = {
                "set_id": item.get("set_id"),
                "piece_id": item.get("piece_id"),
                "vertices": vertices,
            }
        else:
            raise ValueError(
                f"Placement at index {idx} must provide 'vertices' or 'center'."
            )
        normalized.append(entry)

    return normalized

def _compute_num_sets(
    placements: List[Dict[str, Any]],
    input_pieces: List[Dict[str, Any]],
) -> int:
    """
    Compute number of complete sets packed:
    - Primary: based on piece_id counts relative to required quantity per set.
    - Fallback: max(set_id) when set_id is provided and piece_id matching is unavailable.
    """
    if not placements:
        return 0

    required: Dict[str, int] = {}
    for piece in input_pieces:
        pid = piece.get("id")
        qty = int(piece.get("quantity", 1))
        if pid is not None and qty > 0:
            required[str(pid)] = required.get(str(pid), 0) + qty

    placed_counts: Dict[str, int] = {}
    has_piece_ids = False
    for p in placements:
        pid = p.get("piece_id")
        if pid is not None:
            has_piece_ids = True
            key = str(pid)
            placed_counts[key] = placed_counts.get(key, 0) + 1

    if required and has_piece_ids:
        return min(placed_counts.get(pid, 0) // qty for pid, qty in required.items())

    set_ids = [
        int(p["set_id"])
        for p in placements
        if p.get("set_id") is not None
    ]
    return max(set_ids) if set_ids else 0


# def validate_and_measure(
#     placements: List[Dict[str, Any]],
#     sheet_l: float,
#     sheet_w: float,
#     input_pieces: List[Dict[str, Any]],
#     gap: float = DEFAULT_GAP,
#     eps: float = DEFAULT_EPS,
# ) -> Dict[str, Any]:
#     """
#     Validate placements with Shapely and compute all per-case metrics.

#     Validation checks:
#     1. Every placement forms a valid, non-empty polygon with >= 3 vertices and area > eps.
#     2. Every polygon lies inside [0, L] x [0, W] with boundary clearance >= gap - eps.
#     3. No overlaps and pairwise clearance >= gap - eps between any two placed polygons.
#     """
#     errors: List[str] = []
#     polygons: List[Tuple[int, Polygon, Tuple[float, float, float, float]]] = []
#     min_required_gap = gap - eps

#     for idx, p in enumerate(placements):
#         verts = p.get("vertices", [])
#         if len(verts) < 3:
#             errors.append(
#                 f"Placement {idx} (piece_id={p.get('piece_id')}): fewer than 3 vertices."
#             )
#             continue

#         poly = Polygon(verts)
#         if poly.is_empty:
#             errors.append(
#                 f"Placement {idx} (piece_id={p.get('piece_id')}): empty polygon."
#             )
#             continue
#         if not poly.is_valid:
#             errors.append(
#                 f"Placement {idx} (piece_id={p.get('piece_id')}): invalid/self-intersecting polygon."
#             )
#             continue
#         if poly.area <= eps:
#             errors.append(
#                 f"Placement {idx} (piece_id={p.get('piece_id')}): degenerate polygon (area={poly.area:.6g})."
#             )
#             continue

#         bounds = poly.bounds  # (minx, miny, maxx, maxy)
#         minx, miny, maxx, maxy = bounds

#         if (
#             minx < -eps
#             or miny < -eps
#             or maxx > sheet_l + eps
#             or maxy > sheet_w + eps
#         ):
#             errors.append(
#                 f"Placement {idx} (piece_id={p.get('piece_id')}): out of sheet bounds "
#                 f"[0, {sheet_l}] x [0, {sheet_w}] (bounds={bounds})."
#             )
#         elif (
#             minx < min_required_gap
#             or miny < min_required_gap
#             or maxx > sheet_l - min_required_gap
#             or maxy > sheet_w - min_required_gap
#         ):
#             min_edge_gap = min(minx, miny, sheet_l - maxx, sheet_w - maxy)
#             errors.append(
#                 f"Placement {idx} (piece_id={p.get('piece_id')}): boundary clearance "
#                 f"{min_edge_gap:.6f} mm < {gap} mm."
#             )

#         polygons.append((idx, poly, bounds))

#     # Sweep-line pairwise overlap & minimum clearance check sorted by minx
#     sorted_polys = sorted(polygons, key=lambda item: item[2][0])
#     n_polys = len(sorted_polys)
#     for i in range(n_polys):
#         idx_i, poly_i, (minx_i, miny_i, maxx_i, maxy_i) = sorted_polys[i]
#         x_cutoff = maxx_i + min_required_gap
#         for j in range(i + 1, n_polys):
#             idx_j, poly_j, (minx_j, miny_j, maxx_j, maxy_j) = sorted_polys[j]
#             if minx_j > x_cutoff:
#                 break
#             # Fast AABB vertical clearance filter
#             if maxy_i + min_required_gap < miny_j or maxy_j + min_required_gap < miny_i:
#                 continue

#             dist = poly_i.distance(poly_j)
#             if dist < min_required_gap:
#                 if dist <= eps and poly_i.intersects(poly_j):
#                     errors.append(
#                         f"Overlap/touch between placement {idx_i} and {idx_j} (distance={dist:.6f} mm)."
#                     )
#                 else:
#                     errors.append(
#                         f"Clearance violation between placement {idx_i} and {idx_j}: "
#                         f"distance={dist:.6f} mm < {gap} mm."
#                     )

#     if polygons:
#         valid_geoms = [p[1] for p in polygons]
#         used_area = float(unary_union(valid_geoms).area)
#         max_x = float(max(p[2][2] for p in polygons))
#     else:
#         used_area = 0.0
#         max_x = 0.0

#     sheet_area = sheet_l * sheet_w
#     if max_x > 0.0 and sheet_w > 0.0:
#         utilization_rate = (used_area / (max_x * sheet_w)) * 100.0
#     elif sheet_area > 0.0:
#         utilization_rate = (used_area / sheet_area) * 100.0
#     else:
#         utilization_rate = 0.0

#     waste_rate = 100.0 - utilization_rate
#     num_sets = _compute_num_sets(placements, input_pieces)
#     is_valid = len(errors) == 0

#     return {
#         "is_valid": is_valid,
#         "status": "Success" if is_valid else "Failed",
#         "errors": errors,
#         "num_placements": len(placements),
#         "num_sets": num_sets,
#         "used_area": used_area,
#         "max_x": max_x,
#         "utilization_rate": utilization_rate,
#         "waste_rate": waste_rate,
#     }
def validate_and_measure(
    placements: List[Dict[str, Any]],
    sheet_l: float,
    sheet_w: float,
    input_pieces: List[Dict[str, Any]],
    gap: float = DEFAULT_GAP,
    eps: float = DEFAULT_EPS,
) -> Dict[str, Any]:
    """
    Validate polygon and circle placements with Shapely and compute per-case metrics.
    """
    errors: List[str] = []
    # (idx, kind, geom_or_center, radius, bounds, area_geom)
    shapes: List[Tuple[int, str, Any, float, Tuple[float, float, float, float], Polygon]] = []
    min_required_gap = gap - eps

    piece_specs: Dict[str, Dict[str, Any]] = {
        str(piece["id"]): piece for piece in input_pieces if "id" in piece
    }

    for idx, p in enumerate(placements):
        pid = str(p.get("piece_id"))
        spec = piece_specs.get(pid, {})

        if "center" in p:
            if "radius" not in spec:
                errors.append(
                    f"Placement {idx} (piece_id={pid}): circle placement references non-circle piece."
                )
                continue
            r = float(spec["radius"])
            if r <= eps:
                errors.append(
                    f"Placement {idx} (piece_id={pid}): invalid circle radius ({r})."
                )
                continue
            cx, cy = float(p["center"][0]), float(p["center"][1])
            bounds = (cx - r, cy - r, cx + r, cy + r)
            minx, miny, maxx, maxy = bounds

            if (
                minx < -eps
                or miny < -eps
                or maxx > sheet_l + eps
                or maxy > sheet_w + eps
            ):
                errors.append(
                    f"Placement {idx} (piece_id={pid}): circle out of sheet bounds "
                    f"[0, {sheet_l}] x [0, {sheet_w}] (bounds={bounds})."
                )
            elif (
                minx < min_required_gap
                or miny < min_required_gap
                or maxx > sheet_l - min_required_gap
                or maxy > sheet_w - min_required_gap
            ):
                min_edge_gap = min(minx, miny, sheet_l - maxx, sheet_w - maxy)
                errors.append(
                    f"Placement {idx} (piece_id={pid}): boundary clearance "
                    f"{min_edge_gap:.6f} mm < {gap} mm."
                )

            center_pt = Point(cx, cy)
            shapes.append((idx, "circle", center_pt, r, bounds, center_pt.buffer(r, quad_segs=128)))
            continue

        verts = p.get("vertices", [])
        if len(verts) < 3:
            errors.append(
                f"Placement {idx} (piece_id={pid}): fewer than 3 vertices."
            )
            continue

        poly = Polygon(verts)
        if poly.is_empty:
            errors.append(
                f"Placement {idx} (piece_id={pid}): empty polygon."
            )
            continue
        if not poly.is_valid:
            errors.append(
                f"Placement {idx} (piece_id={pid}): invalid/self-intersecting polygon."
            )
            continue
        if poly.area <= eps:
            errors.append(
                f"Placement {idx} (piece_id={pid}): degenerate polygon (area={poly.area:.6g})."
            )
            continue

        bounds = poly.bounds
        minx, miny, maxx, maxy = bounds

        if (
            minx < -eps
            or miny < -eps
            or maxx > sheet_l + eps
            or maxy > sheet_w + eps
        ):
            errors.append(
                f"Placement {idx} (piece_id={pid}): out of sheet bounds "
                f"[0, {sheet_l}] x [0, {sheet_w}] (bounds={bounds})."
            )
        elif (
            minx < min_required_gap
            or miny < min_required_gap
            or maxx > sheet_l - min_required_gap
            or maxy > sheet_w - min_required_gap
        ):
            min_edge_gap = min(minx, miny, sheet_l - maxx, sheet_w - maxy)
            errors.append(
                f"Placement {idx} (piece_id={pid}): boundary clearance "
                f"{min_edge_gap:.6f} mm < {gap} mm."
            )

        shapes.append((idx, "poly", poly, 0.0, bounds, poly))

    sorted_shapes = sorted(shapes, key=lambda item: item[4][0])
    n_shapes = len(sorted_shapes)
    for i in range(n_shapes):
        idx_i, kind_i, geom_i, r_i, (minx_i, miny_i, maxx_i, maxy_i), _ = sorted_shapes[i]
        x_cutoff = maxx_i + min_required_gap
        for j in range(i + 1, n_shapes):
            idx_j, kind_j, geom_j, r_j, (minx_j, miny_j, maxx_j, maxy_j), _ = sorted_shapes[j]
            if minx_j > x_cutoff:
                break
            if maxy_i + min_required_gap < miny_j or maxy_j + min_required_gap < miny_i:
                continue

            if kind_i == "poly" and kind_j == "poly":
                dist = geom_i.distance(geom_j)
            elif kind_i == "circle" and kind_j == "circle":
                dist = geom_i.distance(geom_j) - r_i - r_j
            elif kind_i == "circle":
                dist = geom_i.distance(geom_j) - r_i
            else:
                dist = geom_j.distance(geom_i) - r_j

            if dist < min_required_gap:
                if dist <= eps:
                    errors.append(
                        f"Overlap/touch between placement {idx_i} and {idx_j} (distance={dist:.6f} mm)."
                    )
                else:
                    errors.append(
                        f"Clearance violation between placement {idx_i} and {idx_j}: "
                        f"distance={dist:.6f} mm < {gap} mm."
                    )

    if shapes:
        valid_geoms = [s[5] for s in shapes]
        used_area = float(unary_union(valid_geoms).area)
        max_x = float(max(s[4][2] for s in shapes))
    else:
        used_area = 0.0
        max_x = 0.0

    sheet_area = sheet_l * sheet_w
    if max_x > 0.0 and sheet_w > 0.0:
        utilization_rate = (used_area / (max_x * sheet_w)) * 100.0
    elif sheet_area > 0.0:
        utilization_rate = (used_area / sheet_area) * 100.0
    else:
        utilization_rate = 0.0

    waste_rate = 100.0 - utilization_rate
    num_sets = _compute_num_sets(placements, input_pieces)
    is_valid = len(errors) == 0

    return {
        "is_valid": is_valid,
        "status": "Success" if is_valid else "Failed",
        "errors": errors,
        "num_placements": len(placements),
        "num_sets": num_sets,
        "used_area": used_area,
        "max_x": max_x,
        "utilization_rate": utilization_rate,
        "waste_rate": waste_rate,
    }

def _evaluate_single_case(
    task: Tuple[str, str, str, float, float, float]
) -> Dict[str, Any]:
    """Worker entrypoint: run solver on one JSON case, save input & output JSONs, validate & score."""
    input_path_str, saved_input_dir_str, output_dir_str, time_limit, gap, eps = task
    input_path = Path(input_path_str)
    saved_input_dir = Path(saved_input_dir_str)
    output_dir = Path(output_dir_str)
    case_id = input_path.stem

    saved_input_path = saved_input_dir / input_path.name
    output_path = output_dir / f"{case_id}_output.json"

    # Copy original input JSON into results/<solver_stem>/input/
    if input_path.resolve() != saved_input_path.resolve():
        shutil.copy2(input_path, saved_input_path)

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    sheet_l = float(data.get("L", DEFAULT_SHEET_L))
    sheet_w = float(data.get("W", DEFAULT_SHEET_W))
    input_pieces = data.get("pieces", [])

    # Pass a deep copy so a solver mutating `data` cannot corrupt validation inputs
    solver_input = copy.deepcopy(data)

    placements: List[Dict[str, Any]] = []
    solver_error: Optional[str] = None

    t0 = time.perf_counter()
    try:
        assert _WORKER_SOLVE_FN is not None, "Worker solver was not initialized."
        if _WORKER_ACCEPTS_TIME_LIMIT:
            raw_result = _WORKER_SOLVE_FN(solver_input, time_limit=time_limit)
        else:
            raw_result = _WORKER_SOLVE_FN(solver_input)
        runtime_sec = time.perf_counter() - t0
        placements = _normalize_placements(raw_result)
    except Exception as exc:
        runtime_sec = time.perf_counter() - t0
        solver_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    runtime_ms = runtime_sec * 1000.0

    # Save per-case output JSON into results/<solver_stem>/output/
    output_payload = {"placements": placements}
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    if solver_error is not None:
        return {
            "case_id": case_id,
            "input_file": str(saved_input_path),
            "output_file": str(output_path),
            "is_valid": False,
            "status": "Failed",
            "errors": [solver_error],
            "num_placements": 0,
            "num_sets": 0,
            "used_area": 0.0,
            "max_x": 0.0,
            "utilization_rate": 0.0,
            "waste_rate": 100.0,
            "runtime_sec": runtime_sec,
            "runtime_ms": runtime_ms,
        }

    metrics = validate_and_measure(
        placements=placements,
        sheet_l=sheet_l,
        sheet_w=sheet_w,
        input_pieces=input_pieces,
        gap=gap,
        eps=eps,
    )

    return {
        "case_id": case_id,
        "input_file": str(saved_input_path),
        "output_file": str(output_path),
        "is_valid": metrics["is_valid"],
        "status": metrics["status"],
        "errors": metrics["errors"],
        "num_placements": metrics["num_placements"],
        "num_sets": metrics["num_sets"],
        "used_area": metrics["used_area"],
        "max_x": metrics["max_x"],
        "utilization_rate": metrics["utilization_rate"],
        "waste_rate": metrics["waste_rate"],
        "runtime_sec": runtime_sec,
        "runtime_ms": runtime_ms,
    }


def _stat_bundle(
    records: List[Dict[str, Any]], key: str
) -> Tuple[float, float, str, float, str]:
    """Return (avg, min_val, min_case, max_val, max_case) for a numeric metric."""
    if not records:
        return 0.0, 0.0, "N/A", 0.0, "N/A"
    avg_val = sum(float(r[key]) for r in records) / len(records)
    min_rec = min(records, key=lambda r: float(r[key]))
    max_rec = max(records, key=lambda r: float(r[key]))
    return (
        avg_val,
        float(min_rec[key]),
        str(min_rec["case_id"]),
        float(max_rec[key]),
        str(max_rec["case_id"]),
    )


def build_summary(
    records: List[Dict[str, Any]],
    solver_path: Path,
    dataset_dir: Path,
    time_limit: float,
    workers: int,
    gap: float,
    eps: float,
    wall_time_sec: float,
) -> Dict[str, Any]:
    """Aggregate per-case results into the final benchmark summary payload."""
    records_sorted = sorted(records, key=lambda r: r["case_id"])
    total = len(records_sorted)
    valid_records = [r for r in records_sorted if r["is_valid"]]
    valid_count = len(valid_records)
    invalid_count = total - valid_count
    valid_pct = (valid_count / total * 100.0) if total > 0 else 0.0

    # Quality metrics are aggregated over valid cases so invalid placements cannot skew scores
    avg_sets, min_sets, min_sets_case, max_sets, max_sets_case = _stat_bundle(
        valid_records, "num_sets"
    )
    avg_util, min_util, min_util_case, max_util, max_util_case = _stat_bundle(
        valid_records, "utilization_rate"
    )
    avg_waste, min_waste, min_waste_case, max_waste, max_waste_case = _stat_bundle(
        valid_records, "waste_rate"
    )
    # Runtime is measured across all evaluated cases
    avg_rt_ms, min_rt_ms, min_rt_case, max_rt_ms, max_rt_case = _stat_bundle(
        records_sorted, "runtime_ms"
    )

    return {
        "metadata": {
            "solver_name": solver_path.stem,
            "solver_path": str(solver_path.resolve()),
            "dataset_path": str(dataset_dir.resolve()),
            "time_limit_sec": time_limit,
            "workers": workers,
            "min_gap_mm": gap,
            "eps": eps,
            "wall_time_sec": wall_time_sec,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "summary": {
            "total_cases": total,
            "success_cases": valid_count,
            "failed_cases": invalid_count,
            "success_rate_pct": valid_pct,
            "average_sets": avg_sets,
            "min_sets": int(min_sets) if valid_records else 0,
            "min_sets_case": min_sets_case,
            "max_sets": int(max_sets) if valid_records else 0,
            "max_sets_case": max_sets_case,
            "average_utilization_pct": avg_util,
            "min_utilization_pct": min_util,
            "min_utilization_case": min_util_case,
            "max_utilization_pct": max_util,
            "max_utilization_case": max_util_case,
            "average_waste_rate_pct": avg_waste,
            "min_waste_rate_pct": min_waste,
            "min_waste_rate_case": min_waste_case,
            "max_waste_rate_pct": max_waste,
            "max_waste_rate_case": max_waste_case,
            "average_runtime_ms": avg_rt_ms,
            "min_runtime_ms": min_rt_ms,
            "min_runtime_case": min_rt_case,
            "max_runtime_ms": max_rt_ms,
            "max_runtime_case": max_rt_case,
        },
        "cases": records_sorted,
    }


def format_console_report(summary_data: Dict[str, Any]) -> str:
    """Format the summary metrics into the requested console report layout."""
    s = summary_data["summary"]
    m = summary_data["metadata"]
    lines = [
        f"Total Cases           : {s['total_cases']}",
        f"Success Cases         : {s['success_cases']}",
        f"Failed Cases          : {s['failed_cases']}",
        f"Success Rate          : {s['success_rate_pct']:.2f}%",
        "",
        f"Average Sets (n)      : {s['average_sets']:.2f}",
        f"Min Sets              : {s['min_sets']}  ({s['min_sets_case']})",
        f"Max Sets              : {s['max_sets']}  ({s['max_sets_case']})",
        "",
        f"Average Utilization   : {s['average_utilization_pct']:.2f}%",
        f"Min Utilization       : {s['min_utilization_pct']:.2f}% ({s['min_utilization_case']})",
        f"Max Utilization       : {s['max_utilization_pct']:.2f}% ({s['max_utilization_case']})",
        "",
        f"Average Waste Rate    : {s['average_waste_rate_pct']:.2f}%",
        f"Min Waste Rate        : {s['min_waste_rate_pct']:.2f}% ({s['min_waste_rate_case']})",
        f"Max Waste Rate        : {s['max_waste_rate_pct']:.2f}% ({s['max_waste_rate_case']})",
        "",
        f"Average Runtime       : {s['average_runtime_ms']:.2f} ms",
        f"Min Runtime           : {s['min_runtime_ms']:.2f} ms ({s['min_runtime_case']})",
        f"Max Runtime           : {s['max_runtime_ms']:.2f} ms ({s['max_runtime_case']})",
        f"Total Elapsed Time    : {m['wall_time_sec']:.2f} s",
        "",
        "================================",
    ]
    return "\n".join(lines)


def discover_test_cases(
    dataset_dir: Path, pattern: str = "*.json", limit: Optional[int] = None
) -> List[Path]:
    """Find and sort test case JSON files in the dataset directory."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    cases = sorted(p for p in dataset_dir.glob(pattern) if p.is_file())
    if limit is not None and limit > 0:
        cases = cases[:limit]
    return cases


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parallel CLI benchmark runner for 2D Irregular Polygon Nesting solvers."
    )
    parser.add_argument(
        "--solver",
        required=True,
        type=Path,
        help="Path to Python solver file (e.g. solve-lattice.py) defining solve(data, time_limit=...).",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Directory containing test case JSON files (e.g. set_000000.json .. set_000999.json).",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=10.0,
        help="Per-case time limit in seconds passed to solver.solve (default: 10.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Number of parallel worker processes (default: CPU count).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Root directory where <solver_stem>/ results are stored (default: results).",
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=DEFAULT_GAP,
        help=f"Minimum required clearance gap in mm (default: {DEFAULT_GAP}).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=DEFAULT_EPS,
        help=f"Numerical tolerance in mm for geometric checks (default: {DEFAULT_EPS}).",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.json",
        help="Glob pattern for test case files inside --dataset (default: *.json).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of test cases to run (useful for quick smoke tests).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    solver_path = args.solver.resolve()
    dataset_dir = args.dataset.resolve()

    # Validate solver loadability upfront before spawning worker processes
    get_solver_callable(solver_path)

    test_cases = discover_test_cases(dataset_dir, pattern=args.pattern, limit=args.limit)
    if not test_cases:
        print(
            f"No test cases matching '{args.pattern}' found in {dataset_dir}",
            file=sys.stderr,
        )
        return 1

    solver_stem = solver_path.stem
    solver_results_dir = args.results_dir / solver_stem
    saved_inputs_dir = solver_results_dir / "input"
    outputs_dir = solver_results_dir / "output"
    saved_inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(args.workers, len(test_cases)))
    tasks = [
        (
            str(case_path),
            str(saved_inputs_dir),
            str(outputs_dir),
            args.time_limit,
            args.gap,
            args.eps,
        )
        for case_path in test_cases
    ]

    records: List[Dict[str, Any]] = []
    wall_t0 = time.perf_counter()

    if workers == 1:
        _init_worker(str(solver_path))
        for idx, task in enumerate(tasks, start=1):
            records.append(_evaluate_single_case(task))
            if idx % 100 == 0 or idx == len(tasks):
                print(
                    f"[{solver_stem}] Completed {idx}/{len(tasks)} cases...",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(solver_path),),
        ) as executor:
            futures = [executor.submit(_evaluate_single_case, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), start=1):
                records.append(fut.result())
                if idx % 100 == 0 or idx == len(tasks):
                    print(
                        f"[{solver_stem}] Completed {idx}/{len(tasks)} cases...",
                        file=sys.stderr,
                        flush=True,
                    )

    wall_time_sec = time.perf_counter() - wall_t0

    summary_data = build_summary(
        records=records,
        solver_path=solver_path,
        dataset_dir=dataset_dir,
        time_limit=args.time_limit,
        workers=workers,
        gap=args.gap,
        eps=args.eps,
        wall_time_sec=wall_time_sec,
    )

    summary_path = solver_results_dir / "benchmark_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(format_console_report(summary_data))
    print(f"Saved summary to: {summary_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())