import argparse
import json
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import shapely
from shapely import STRtree, lib, prepare
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box

# Conservative clearance safely above the 1.000 mm requirement.
CLEARANCE = 1.25
EDGE_EPS = 1.05
# Giới hạn góc xoay (ví dụ: (0.0, 90.0, 180.0, 270.0); sửa trực tiếp tuple này theo nhu cầu)
ALLOWED_ANGLES = (0.0, 90.0, 180.0, 270.0)
FINE_SLIDE_TOL = 0.03
COARSE_SLIDE_TOL = 0.45
# Cấu hình thuật toán Raster thuần túy
DEFAULT_MODE = "hybrid"  # "hybrid" (kết hợp Vector + Raster), "raster" (Raster thuần), "vector" (Vector thuần)
RASTER_RES = 2.0  # Độ phân giải mặc định của lưới raster (mm/pixel)
RASTER_RES_SCHEDULE = (2.0, 2.5, 3.0, 1.5)  # Các độ phân giải luân phiên khi chạy multi-start
_HANDLE_ALLOW = np.intc(0)
_EMPTY_HOLES = np.empty((0,), dtype=object)


@dataclass
class PieceVariant:
    angle: float
    pw: float
    ph: float
    verts: object  # (V, 2) float64 array normalized to [0, pw] x [0, ph]
    norm_poly: object  # Shapely Polygon normalized to [0, pw] x [0, ph]
    buf_poly: object  # Shapely buffered geometry (unshifted)
    buf_coords: object  # (B, 2) float64 exterior coords of buf_poly, or None if complex
    buf_bounds: tuple  # (bx0, by0, bx1, by1)
    key_verts: tuple  # tuple of (kx, ky) local key vertices
    pocket_pts: tuple  # tuple of (px, py) local pocket center points
    sample_pts: object  # (S, 2) float64 points strictly inside norm_poly for fast occ reject
    circle_offset: tuple  # (radius, radius) for circles, else None


@dataclass
class PieceType:
    piece_id: str
    kind: str  # "poly" or "circle"
    quantity: int
    radius: float
    area: float
    concavity: float
    max_dim: float
    min_dim: float
    aspect: float
    variants: list


@dataclass
class RasterVariant:
    """Biểu diễn mặt nạ nhị phân nén bit (bit-packed) của một biến thể mảnh trên lưới raster."""
    variant: PieceVariant
    paint_cols: tuple  # tuple of (scan_off, bitmask_int) cho đa giác gốc (không clearance)
    paint_y_off: int  # offset bit theo trục bitmask (trục ngắn)
    check_runs: tuple  # tuple of (scan_off, shift_bit, run_len, smear_shifts) cho đa giác nở CLEARANCE
    scan_min: int
    scan_max: int
    bit_min: int
    bit_max: int
    valid_bit_mask: int
    scan_span: float  # kích thước thật theo trục quét (pw nếu landscape, ph nếu portrait)
    bit_span: float  # kích thước thật theo trục bitmask
    scan_span_px: int


def _strip_closing_vertex(pts):
    if len(pts) >= 2 and np.allclose(pts[0], pts[-1], atol=1e-9):
        return pts[:-1]
    return pts


def _extract_angles(poly, allowed_angles=ALLOWED_ANGLES):
    seen = []
    for a in allowed_angles:
        ang = round(float(a) % 360.0, 4)
        if all(min(abs(ang - s), 360.0 - abs(ang - s)) > 1e-6 for s in seen):
            seen.append(ang)
    return seen


def _extract_local_features(norm_poly, pw, ph):
    coords = np.asarray(norm_poly.exterior.coords[:-1], dtype=np.float64)
    n = len(coords)
    key_pts = []
    if n > 0:
        idxs = {
            int(np.argmin(coords[:, 0])),
            int(np.argmax(coords[:, 0])),
            int(np.argmin(coords[:, 1])),
            int(np.argmax(coords[:, 1])),
        }
        step = max(1, n // 6)
        for k in range(0, n, step):
            idxs.add(k)
        for k in sorted(idxs):
            key_pts.append((float(coords[k, 0]), float(coords[k, 1])))

    pocket_pts = []
    try:
        hull = norm_poly.convex_hull
        if hull.area - norm_poly.area > max(50.0, 0.02 * norm_poly.area):
            diff = hull.difference(norm_poly)
            geoms = list(diff.geoms) if hasattr(diff, "geoms") else [diff]
            for g in geoms:
                if g.area > max(30.0, 0.015 * norm_poly.area):
                    rp = g.representative_point()
                    pocket_pts.append((float(rp.x), float(rp.y)))
                    gx0, gy0, gx1, gy1 = g.bounds
                    pocket_pts.append((float(0.5 * (gx0 + gx1)), float(0.5 * (gy0 + gy1))))
    except Exception:
        pass

    samples = []
    try:
        rp = norm_poly.representative_point()
        samples.append((float(rp.x), float(rp.y)))
        eroded = norm_poly.buffer(-min(3.0, 0.1 * min(pw, ph)))
        if not eroded.is_empty:
            geoms = list(eroded.geoms) if hasattr(eroded, "geoms") else [eroded]
            for g in geoms[:2]:
                ec = np.asarray(g.exterior.coords[:-1], dtype=np.float64)
                if len(ec) > 0:
                    step = max(1, len(ec) // 6)
                    for p in ec[::step][:6]:
                        samples.append((float(p[0]), float(p[1])))
                grp = g.representative_point()
                samples.append((float(grp.x), float(grp.y)))
    except Exception:
        pass
    if not samples:
        samples.append((0.5 * pw, 0.5 * ph))

    return tuple(key_pts), tuple(pocket_pts), np.asarray(samples[:6], dtype=np.float64)


def build_piece_type(spec, length, width):
    pid = str(spec["id"])
    qty = int(spec.get("quantity", 1))
    max_w = length - 2.0 * EDGE_EPS
    max_h = width - 2.0 * EDGE_EPS
    half_c = CLEARANCE / 2.0

    if "vertices" in spec:
        orig_pts = _strip_closing_vertex(np.asarray(spec["vertices"], dtype=np.float64))
        base_poly = Polygon(orig_pts)
        if not base_poly.is_valid:
            base_poly = base_poly.buffer(0)
        if base_poly.is_empty or base_poly.area <= 0:
            raise ValueError(f"Invalid polygon: {pid}")

        center = (orig_pts.min(axis=0) + orig_pts.max(axis=0)) / 2.0
        centered_pts = orig_pts - center
        centered_poly = translate(base_poly, xoff=-float(center[0]), yoff=-float(center[1]))

        area = float(base_poly.area)
        concavity = max(0.0, float(base_poly.convex_hull.area) - area)
        try:
            mrr = base_poly.minimum_rotated_rectangle
            mc = np.asarray(mrr.exterior.coords, dtype=np.float64)
            e1 = math.hypot(mc[1, 0] - mc[0, 0], mc[1, 1] - mc[0, 1])
            e2 = math.hypot(mc[2, 0] - mc[1, 0], mc[2, 1] - mc[1, 1])
            max_dim = max(e1, e2)
            min_dim = max(1e-6, min(e1, e2))
        except Exception:
            bx0, by0, bx1, by1 = base_poly.bounds
            max_dim = max(bx1 - bx0, by1 - by0)
            min_dim = max(1e-6, min(bx1 - bx0, by1 - by0))

        angles = _extract_angles(base_poly)
        variants = []
        seen_norms = []

        for angle in angles:
            rad = math.radians(angle)
            c, s = math.cos(rad), math.sin(rad)
            rot_mat = np.array([[c, -s], [s, c]], dtype=np.float64)
            rot_verts = centered_pts @ rot_mat.T
            minx = float(rot_verts[:, 0].min())
            miny = float(rot_verts[:, 1].min())
            maxx = float(rot_verts[:, 0].max())
            maxy = float(rot_verts[:, 1].max())
            pw = maxx - minx
            ph = maxy - miny
            if pw > max_w or ph > max_h:
                continue

            norm_verts = rot_verts - np.array([minx, miny], dtype=np.float64)
            norm_poly = Polygon(norm_verts)
            if not norm_poly.is_valid:
                norm_poly = rotate(centered_poly, angle, origin=(0.0, 0.0), use_radians=False)
                nx0, ny0, nx1, ny1 = norm_poly.bounds
                norm_poly = translate(norm_poly, xoff=-nx0, yoff=-ny0)
                norm_verts = _strip_closing_vertex(np.asarray(norm_poly.exterior.coords, dtype=np.float64))
                pw, ph = nx1 - nx0, ny1 - ny0

            is_dup = False
            for spw, sph, spoly in seen_norms:
                if abs(pw - spw) < 1e-3 and abs(ph - sph) < 1e-3:
                    if norm_poly.symmetric_difference(spoly).area < 1e-2 * max(1.0, area * 1e-4):
                        is_dup = True
                        break
            if is_dup:
                continue
            seen_norms.append((pw, ph, norm_poly))

            buf_poly = norm_poly.buffer(half_c, join_style=1, quad_segs=16)
            if buf_poly.geom_type == "Polygon" and len(buf_poly.interiors) == 0:
                buf_coords = np.asarray(buf_poly.exterior.coords, dtype=np.float64)
            else:
                buf_coords = None
            key_verts, pocket_pts, sample_pts = _extract_local_features(norm_poly, pw, ph)
            variants.append(
                PieceVariant(
                    angle=angle,
                    pw=pw,
                    ph=ph,
                    verts=norm_verts,
                    norm_poly=norm_poly,
                    buf_poly=buf_poly,
                    buf_coords=buf_coords,
                    buf_bounds=buf_poly.bounds,
                    key_verts=key_verts,
                    pocket_pts=pocket_pts,
                    sample_pts=sample_pts,
                    circle_offset=None,
                )
            )

        return PieceType(
            piece_id=pid,
            kind="poly",
            quantity=qty,
            radius=0.0,
            area=area,
            concavity=concavity,
            max_dim=max_dim,
            min_dim=min_dim,
            aspect=max_dim / min_dim,
            variants=variants,
        )

    radius = float(spec["radius"])
    diam = 2.0 * radius
    variants = []
    if diam <= max_w and diam <= max_h:
        norm_poly = Point(radius, radius).buffer(radius, quad_segs=64)
        circle_verts = _strip_closing_vertex(np.asarray(norm_poly.exterior.coords, dtype=np.float64))
        safe_buf_r = (radius + half_c) / math.cos(math.pi / 256.0) + 0.002
        buf_poly = Point(radius, radius).buffer(safe_buf_r, quad_segs=64)
        buf_coords = np.asarray(buf_poly.exterior.coords, dtype=np.float64)
        key_verts = (
            (0.0, radius),
            (diam, radius),
            (radius, 0.0),
            (radius, diam),
        )
        d = radius * 0.55
        sample_pts = np.asarray(
            [
                (radius, radius),
                (radius - d, radius),
                (radius + d, radius),
                (radius, radius - d),
                (radius, radius + d),
            ],
            dtype=np.float64,
        )
        variants.append(
            PieceVariant(
                angle=0.0,
                pw=diam,
                ph=diam,
                verts=circle_verts,
                norm_poly=norm_poly,
                buf_poly=buf_poly,
                buf_coords=buf_coords,
                buf_bounds=buf_poly.bounds,
                key_verts=key_verts,
                pocket_pts=(),
                sample_pts=sample_pts,
                circle_offset=(radius, radius),
            )
        )

    return PieceType(
        piece_id=pid,
        kind="circle",
        quantity=qty,
        radius=radius,
        area=math.pi * radius * radius,
        concavity=0.0,
        max_dim=diam,
        min_dim=diam,
        aspect=1.0,
        variants=variants,
    )


# ==============================================================================
# PURE RASTER NESTING ENGINE (Bit-Parallel Asymmetric Conservative Raster BLF)
# ==============================================================================


def _smear_shifts(run_len):
    """Chuỗi phép dịch bit nhân đôi (binary doubling) để giãn mặt nạ bit theo độ dài run_len."""
    if run_len <= 1:
        return ()
    k = run_len.bit_length() - 1
    p = 1 << k
    shifts = []
    s = 1
    while s < p:
        shifts.append(s)
        s <<= 1
    rem = run_len - p
    if rem > 0:
        shifts.append(rem)
    return tuple(shifts)


def _exact_rasterize_poly(poly, res):
    """Raster hóa bảo toàn chính xác (exact conservative cell rasterization):
    mask[iy - iy0, ix - ix0] == True khi và chỉ khi ô vuông [ix*res, (ix+1)*res] x [iy*res, (iy+1)*res]
    giao cắt với đa giác `poly`.
    """
    bx0, by0, bx1, by1 = poly.bounds
    ix0 = int(math.floor(bx0 / res))
    iy0 = int(math.floor(by0 / res))
    ix1 = int(math.floor(bx1 / res)) + 1
    iy1 = int(math.floor(by1 / res)) + 1
    nx = ix1 - ix0
    ny = iy1 - iy0
    if nx <= 0 or ny <= 0:
        return np.zeros((0, 0), dtype=bool), ix0, iy0

    diag_half = res * 0.7071067812 + 1e-6
    xs = (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * res
    ys = (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    pts = shapely.points(gx.ravel(), gy.ravel())

    outer = poly.buffer(diag_half, join_style=2)
    prepare(outer)
    maybe = shapely.intersects(outer, pts).reshape(ny, nx)

    inner = poly.buffer(-diag_half)
    if not inner.is_empty:
        prepare(inner)
        sure = shapely.contains(inner, pts).reshape(ny, nx)
    else:
        sure = np.zeros((ny, nx), dtype=bool)

    rim = maybe & (~sure)
    ry, rx = np.nonzero(rim)
    mask = sure.copy()
    if len(ry) > 0:
        prepare(poly)
        x0s = (rx + ix0) * res
        y0s = (ry + iy0) * res
        cells = shapely.box(x0s, y0s, x0s + res, y0s + res)
        hits = shapely.intersects(poly, cells)
        mask[ry[hits], rx[hits]] = True
    return mask, ix0, iy0


def build_raster_catalog(piece_types, length, width, res=RASTER_RES, portrait=False):
    """Xây dựng bộ mặt nạ raster bất đối xứng (paint = mảnh gốc, check = mảnh nở CLEARANCE)
    cho tất cả biến thể mảnh ở độ phân giải `res` (mm/pixel).

    Chứng minh bảo toàn khe cắt:
    Nếu có điểm p_a thuộc mảnh A và p_b thuộc mảnh B có khoảng cách <= CLEARANCE,
    thì p_a nằm trong B.buffer(CLEARANCE). Ô lưới chứa p_a sẽ vừa giao A (bit 1 trên bàn cắt)
    vừa giao B.buffer(CLEARANCE) (bit 1 trong check_mask của B). Do đó không giao pixel => dist > CLEARANCE.
    """
    pad = int(math.ceil(CLEARANCE / res)) + 3
    scan_len = width if portrait else length
    bit_len = length if portrait else width
    catalog = {}

    for pt in piece_types:
        r_variants = []
        for var in pt.variants:
            paint_mask, px0, py0 = _exact_rasterize_poly(var.norm_poly, res)
            if pt.kind == "circle":
                safe_r = (pt.radius + CLEARANCE) / math.cos(math.pi / 256.0) + 0.002
                check_poly = Point(pt.radius, pt.radius).buffer(safe_r, quad_segs=64)
            else:
                check_poly = var.norm_poly.buffer(CLEARANCE, join_style=1, quad_segs=16)
            check_mask, cx0, cy0 = _exact_rasterize_poly(check_poly, res)

            if portrait:
                # Chuyển vị để trục bitmask luôn là trục ngắn (X), trục quét là trục dài (Y)
                paint_mask = paint_mask.T
                check_mask = check_mask.T
                px0, py0 = py0, px0
                cx0, cy0 = cy0, cx0
                scan_span, bit_span = var.ph, var.pw
            else:
                scan_span, bit_span = var.pw, var.ph

            # Mã hóa paint_mask thành danh sách bitmask nguyên Python theo từng cột quét
            paint_cols = []
            _, pw_px = paint_mask.shape
            for ds in range(pw_px):
                bs = np.flatnonzero(paint_mask[:, ds])
                if len(bs) > 0:
                    bits = 0
                    for b in bs:
                        bits |= 1 << int(b)
                    paint_cols.append((pad + px0 + ds, bits))
            paint_y_off = pad + py0

            # Mã hóa check_mask thành các đoạn liên tục (vertical runs) để dùng phép giãn bit O(log L)
            raw_runs = []
            _, cw_px = check_mask.shape
            for ds in range(cw_px):
                col_bool = check_mask[:, ds]
                if not col_bool.any():
                    continue
                padded = np.concatenate(([False], col_bool, [False]))
                diffs = np.diff(padded.astype(np.int8))
                starts = np.flatnonzero(diffs == 1)
                ends = np.flatnonzero(diffs == -1)
                scan_off = pad + cx0 + ds
                for st, en in zip(starts, ends):
                    run_len = int(en - st)
                    shift_bit = pad + cy0 + int(st)
                    raw_runs.append((scan_off, shift_bit, run_len, _smear_shifts(run_len), ds))

            # Ưu tiên kiểm tra đoạn dài ở vùng giữa mảnh trước để kích hoạt early-exit sớm nhất
            raw_runs.sort(key=lambda r: (-r[2], abs(r[4] - 0.5 * cw_px)))
            check_runs = tuple((r[0], r[1], r[2], r[3]) for r in raw_runs)

            scan_min = int(math.ceil(EDGE_EPS / res))
            scan_max = int(math.floor((scan_len - EDGE_EPS - scan_span) / res))
            bit_min = int(math.ceil(EDGE_EPS / res))
            bit_max = int(math.floor((bit_len - EDGE_EPS - bit_span) / res))
            valid_bit_mask = (
                (((1 << (bit_max - bit_min + 1)) - 1) << bit_min)
                if bit_max >= bit_min
                else 0
            )

            if scan_min <= scan_max and valid_bit_mask != 0 and check_runs:
                r_variants.append(
                    RasterVariant(
                        variant=var,
                        paint_cols=tuple(paint_cols),
                        paint_y_off=paint_y_off,
                        check_runs=check_runs,
                        scan_min=scan_min,
                        scan_max=scan_max,
                        bit_min=bit_min,
                        bit_max=bit_max,
                        valid_bit_mask=valid_bit_mask,
                        scan_span=scan_span,
                        bit_span=bit_span,
                        scan_span_px=int(math.ceil(scan_span / res)),
                    )
                )
        catalog[pt.piece_id] = r_variants
    return catalog, pad


class RasterPackingState:
    """Trạng thái bàn cắt thuần raster (mảng bitmask nguyên Python theo trục ngắn)."""

    def __init__(self, length, width, res, pad, portrait=False):
        self.length = length
        self.width = width
        self.res = res
        self.pad = pad
        self.portrait = portrait
        scan_len = width if portrait else length
        self.grid_scan = int(math.ceil(scan_len / res)) + 2 * pad + 6
        self.sheet_cols = [0] * self.grid_scan
        self.placed_items = []
        self.current_used_x = 0.0
        self.current_used_y = 0.0
        # Bộ nhớ đơn điệu: lưu vị trí scan đầu tiên còn khả năng chứa từng (piece_id, angle)
        self.min_scan_hint = {}

    def checkpoint(self):
        return (
            len(self.placed_items),
            list(self.sheet_cols),
            dict(self.min_scan_hint),
            self.current_used_x,
            self.current_used_y,
        )

    def rollback(self, cp):
        n_items, cols_bak, hint_bak, used_x, used_y = cp
        del self.placed_items[n_items:]
        self.sheet_cols = cols_bak
        self.min_scan_hint = hint_bak
        self.current_used_x = used_x
        self.current_used_y = used_y

    def find_best_pixel(self, piece_id, rv, scan_limit=None, top_mode=False, deadline=None):
        """Quét thuần raster theo thứ tự Bottom-Left / Top-Left trên toàn bộ chiều rộng bàn cắt."""
        key = (piece_id, rv.variant.angle)
        s_start = max(rv.scan_min, self.min_scan_hint.get(key, rv.scan_min))
        s_end = rv.scan_max
        if scan_limit is not None and scan_limit < s_end:
            s_end = scan_limit
        valid_mask = rv.valid_bit_mask
        if s_start > s_end or valid_mask == 0:
            return None

        sheet_cols = self.sheet_cols
        check_runs = rv.check_runs
        check_deadline = deadline is not None

        for gs in range(s_start, s_end + 1):
            if check_deadline and (gs & 31) == 0 and time.perf_counter() >= deadline:
                return None
            forb = 0
            for scan_off, shift_bit, _, shifts in check_runs:
                col = sheet_cols[gs + scan_off]
                if col:
                    m = col >> shift_bit
                    if m:
                        for sh in shifts:
                            m |= m >> sh
                        forb |= m
                        if (forb & valid_mask) == valid_mask:
                            break
            free = valid_mask & (~forb)
            if free:
                self.min_scan_hint[key] = gs
                if top_mode:
                    gb = free.bit_length() - 1
                else:
                    gb = (free & -free).bit_length() - 1
                return gs, gb

        # Nếu đã quét trọn tới rv.scan_max mà không còn chỗ trống, cập nhật hint để bỏ qua lần sau
        if scan_limit is None or s_end >= rv.scan_max:
            self.min_scan_hint[key] = rv.scan_max + 1
        return None

    def add(self, piece_type, rv, gs, gb, set_id):
        sheet_cols = self.sheet_cols
        bit_shift = gb + rv.paint_y_off
        for scan_off, bits in rv.paint_cols:
            sheet_cols[gs + scan_off] |= bits << bit_shift

        if self.portrait:
            x = gb * self.res
            y = gs * self.res
        else:
            x = gs * self.res
            y = gb * self.res

        var = rv.variant
        self.placed_items.append((piece_type, var, x, y, set_id))
        x1 = x + var.pw
        y1 = y + var.ph
        if x1 > self.current_used_x:
            self.current_used_x = x1
        if y1 > self.current_used_y:
            self.current_used_y = y1


def _find_best_raster_placement(state, piece_type, r_variants, policy, piece_idx, rng, deadline):
    """Chọn góc xoay và tọa độ pixel tối ưu cho 1 mảnh trên lưới raster thuần túy."""
    if not r_variants:
        return None

    if policy == 0:
        top_mode = False
    elif policy == 1:
        top_mode = True
    elif policy == 2:
        top_mode = (piece_idx & 1) == 1
    elif policy == 3:
        top_mode = (piece_idx % 3) == 1
    else:
        top_mode = rng.random() < 0.5

    variants = list(r_variants)
    if policy >= 4:
        rng.shuffle(variants)
    else:
        variants.sort(key=lambda rv: (rv.scan_span, rv.bit_span))

    res = state.res
    best = None
    best_edge = float("inf")
    best_bit_score = float("inf")

    for rv in variants:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        scan_limit = (
            None
            if best_edge == float("inf")
            else int(math.floor((best_edge - rv.scan_span) / res))
        )
        pos = state.find_best_pixel(
            piece_type.piece_id,
            rv,
            scan_limit=scan_limit,
            top_mode=top_mode,
            deadline=deadline,
        )
        if pos is None:
            continue
        gs, gb = pos
        edge = gs * res + rv.scan_span
        bit_score = (rv.bit_max - gb) if top_mode else gb
        if edge < best_edge - 1e-6 or (abs(edge - best_edge) <= 1e-6 and bit_score < best_bit_score):
            best_edge = edge
            best_bit_score = bit_score
            best = (rv, gs, gb)
    return best


def _pack_raster_incremental(
    piece_list,
    raster_catalog,
    pad,
    res,
    length,
    width,
    deadline,
    seed,
    order_mode,
    policy,
    portrait,
    batch_sets=1,
    piece_order=None,
):
    rng = random.Random(seed)
    state = RasterPackingState(length, width, res, pad, portrait=portrait)
    set_id = 1
    placed_counter = 0

    while time.perf_counter() < deadline:
        batch_pieces = []
        for _ in range(batch_sets):
            batch_pieces.extend(piece_list)
        ordered = order_piece_list(batch_pieces, order_mode, rng)
        cp = state.checkpoint()
        ok = True

        for piece in ordered:
            if time.perf_counter() >= deadline:
                ok = False
                break
            best = _find_best_raster_placement(
                state,
                piece,
                raster_catalog[piece.piece_id],
                policy,
                placed_counter,
                rng,
                deadline,
            )
            if best is None:
                ok = False
                break
            rv, gs, gb = best
            state.add(piece, rv, gs, gb, set_id)
            placed_counter += 1

        if not ok:
            state.rollback(cp)
            if batch_sets > 1:
                batch_sets = 1
                continue
            break

        if batch_sets > 1:
            start_idx = cp[0]
            counters = {}
            for pos in range(start_idx, len(state.placed_items)):
                pt, var, px, py, _ = state.placed_items[pos]
                cnt = counters.get(pt.piece_id, 0)
                counters[pt.piece_id] = cnt + 1
                sid = set_id + (cnt // pt.quantity)
                state.placed_items[pos] = (pt, var, px, py, sid)
        set_id += batch_sets

    return set_id - 1, state.current_used_x, _state_to_placements(state, piece_order=piece_order)


def _pack_raster_pooled_target(
    piece_list,
    raster_catalog,
    pad,
    res,
    n_sets,
    length,
    width,
    deadline,
    seed,
    order_mode,
    policy,
    portrait,
    piece_order=None,
):
    if n_sets <= 0:
        return False, 0.0, []
    rng = random.Random(seed)
    state = RasterPackingState(length, width, res, pad, portrait=portrait)
    all_pieces = []
    for _ in range(n_sets):
        all_pieces.extend(piece_list)

    ordered = order_piece_list(all_pieces, order_mode, rng)
    counters = {}

    for idx, piece in enumerate(ordered):
        if time.perf_counter() >= deadline:
            return False, 0.0, []
        best = _find_best_raster_placement(
            state,
            piece,
            raster_catalog[piece.piece_id],
            policy,
            idx,
            rng,
            deadline,
        )
        if best is None:
            return False, 0.0, []
        rv, gs, gb = best
        cnt = counters.get(piece.piece_id, 0)
        counters[piece.piece_id] = cnt + 1
        sid = 1 + (cnt // piece.quantity)
        state.add(piece, rv, gs, gb, sid)

    return True, state.current_used_x, _state_to_placements(state, piece_order=piece_order)


# ==============================================================================
# VECTOR NESTING ENGINE (Exact Geometry + Coarse Occ Prefilter)
# ==============================================================================


class PackingState:
    """Tracks placed pieces, prepared buffered geometries, STRtree index, and occupancy grid."""

    def __init__(self, length, width):
        self.length = length
        self.width = width
        self.placed_bufs = []
        self.placed_buf_bounds = []
        self._pb_x0 = np.empty(0, dtype=np.float64)
        self._pb_y0 = np.empty(0, dtype=np.float64)
        self._pb_x1 = np.empty(0, dtype=np.float64)
        self._pb_y1 = np.empty(0, dtype=np.float64)
        self._pb_dirty = False
        self.placed_bounds = []
        self.placed_items = []
        self.placed_pockets = []
        self.placed_keys = []
        self._tree = None
        self._dirty = False
        self.current_used_x = 0.0
        self.current_used_y = 0.0

        self.cell_size = max(6.0, max(length / 500.0, width / 200.0))
        self.grid_nx = max(1, int(math.ceil(length / self.cell_size)))
        self.grid_ny = max(1, int(math.ceil(width / self.cell_size)))
        self.occ = np.zeros((self.grid_ny + 2, self.grid_nx + 2), dtype=np.int16)
        self._occ_cells_stack = []

    def tree(self):
        if self._dirty:
            self._tree = STRtree(self.placed_bufs) if self.placed_bufs else None
            self._dirty = False
        return self._tree

    def _sync_pb(self):
        if self._pb_dirty:
            if self.placed_buf_bounds:
                arr = np.asarray(self.placed_buf_bounds, dtype=np.float64)
                self._pb_x0 = arr[:, 0]
                self._pb_y0 = arr[:, 1]
                self._pb_x1 = arr[:, 2]
                self._pb_y1 = arr[:, 3]
            else:
                self._pb_x0 = self._pb_y0 = self._pb_x1 = self._pb_y1 = np.empty(0, dtype=np.float64)
            self._pb_dirty = False

    def _mark_occ(self, variant, x, y):
        cs = self.cell_size
        erode_r = cs * 0.72
        if variant.pw <= 2.0 * erode_r or variant.ph <= 2.0 * erode_r:
            self._occ_cells_stack.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)))
            return
        poly = translate(variant.norm_poly, xoff=x, yoff=y)
        inner = poly.buffer(-erode_r)
        if inner.is_empty:
            self._occ_cells_stack.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)))
            return
        ix0, iy0, ix1, iy1 = inner.bounds
        cx0 = max(0, int(ix0 / cs))
        cx1 = min(self.grid_nx - 1, int(ix1 / cs))
        cy0 = max(0, int(iy0 / cs))
        cy1 = min(self.grid_ny - 1, int(iy1 / cs))
        if cx0 > cx1 or cy0 > cy1:
            self._occ_cells_stack.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)))
            return
        xs = (np.arange(cx0, cx1 + 1, dtype=np.float64) + 0.5) * cs
        ys = (np.arange(cy0, cy1 + 1, dtype=np.float64) + 0.5) * cs
        gx, gy = np.meshgrid(xs, ys)
        pts = shapely.points(gx.ravel(), gy.ravel())
        inside = shapely.contains(inner, pts).reshape(len(ys), len(xs))
        ry, rx = np.nonzero(inside)
        iy_idx = (ry + cy0).astype(np.int32)
        ix_idx = (rx + cx0).astype(np.int32)
        if len(iy_idx) > 0:
            self.occ[iy_idx, ix_idx] += 1
        self._occ_cells_stack.append((iy_idx, ix_idx))

    def add(self, piece_type, variant, x, y, set_id):
        if variant.buf_coords is not None:
            buf_g = lib.polygons(
                lib.linearrings(variant.buf_coords + np.array([x, y], dtype=np.float64), _HANDLE_ALLOW),
                _EMPTY_HOLES,
            )
        else:
            buf_g = translate(variant.buf_poly, xoff=x, yoff=y)
        prepare(buf_g)
        bx0, by0, bx1, by1 = variant.buf_bounds
        self.placed_bufs.append(buf_g)
        self.placed_buf_bounds.append((bx0 + x, by0 + y, bx1 + x, by1 + y))

        px0, py0, px1, py1 = x, y, x + variant.pw, y + variant.ph
        self.placed_bounds.append((px0, py0, px1, py1))
        self.placed_items.append((piece_type, variant, x, y, set_id))
        self.placed_pockets.extend((x + px, y + py) for px, py in variant.pocket_pts)
        step = max(1, len(variant.key_verts) // 5)
        self.placed_keys.append([(x + kx, y + ky) for kx, ky in variant.key_verts[::step]])
        self._mark_occ(variant, x, y)

        if px1 > self.current_used_x:
            self.current_used_x = px1
        if py1 > self.current_used_y:
            self.current_used_y = py1
        self._dirty = True
        self._pb_dirty = True

    def checkpoint(self):
        return (
            len(self.placed_items),
            len(self.placed_pockets),
            self.current_used_x,
            self.current_used_y,
        )

    def rollback(self, cp):
        n_items, n_pockets, used_x, used_y = cp
        if n_items < len(self.placed_items):
            for _ in range(len(self.placed_items) - n_items):
                iy_idx, ix_idx = self._occ_cells_stack.pop()
                if len(iy_idx) > 0:
                    self.occ[iy_idx, ix_idx] -= 1
            del self.placed_bufs[n_items:]
            del self.placed_buf_bounds[n_items:]
            del self.placed_bounds[n_items:]
            del self.placed_items[n_items:]
            del self.placed_keys[n_items:]
            del self.placed_pockets[n_pockets:]
            self.current_used_x = used_x
            self.current_used_y = used_y
            self._dirty = True
            self._pb_dirty = True

    def make_candidate_buf(self, variant, x, y):
        if variant.buf_coords is not None:
            return lib.polygons(
                lib.linearrings(variant.buf_coords + np.array([x, y], dtype=np.float64), _HANDLE_ALLOW),
                _EMPTY_HOLES,
            )
        return translate(variant.buf_poly, xoff=x, yoff=y)

    def is_free(self, variant, x, y):
        if (
            x < EDGE_EPS
            or y < EDGE_EPS
            or x + variant.pw > self.length - EDGE_EPS
            or y + variant.ph > self.width - EDGE_EPS
        ):
            return False
        t = self.tree()
        if t is None:
            return True
        cand = self.make_candidate_buf(variant, x, y)
        return len(t.query(cand, predicate="intersects")) == 0

    def occ_is_blocked(self, variant, x, y):
        if not self.placed_items:
            return False
        inv_cs = 1.0 / self.cell_size
        occ = self.occ
        for sx, sy in variant.sample_pts:
            if occ[int((y + sy) * inv_cs), int((x + sx) * inv_cs)] > 0:
                return True
        return False

    def is_free_subset(self, variant, x, y, sub):
        bx0, by0, bx1, by1 = variant.buf_bounds
        cx0, cy0, cx1, cy1 = bx0 + x, by0 + y, bx1 + x, by1 + y
        overlaps = [
            g for g, (gx0, gy0, gx1, gy1) in sub
            if gx1 >= cx0 and gx0 <= cx1 and gy1 >= cy0 and gy0 <= cy1
        ]
        if not overlaps:
            return True
        if self.occ_is_blocked(variant, x, y):
            return False
        cand = self.make_candidate_buf(variant, x, y)
        for g in overlaps:
            if lib.intersects(g, cand):
                return False
        return True

    def occ_prefilter(self, variant, coords_xy):
        if len(coords_xy) == 0 or not self.placed_items:
            return np.ones(len(coords_xy), dtype=bool)
        inv_cs = 1.0 / self.cell_size
        pts = coords_xy[:, None, :] + variant.sample_pts[None, :, :]
        ix = (pts[:, :, 0] * inv_cs).astype(np.int32)
        iy = (pts[:, :, 1] * inv_cs).astype(np.int32)
        hit = (self.occ[iy, ix] > 0).any(axis=1)
        return ~hit

    def batch_filter_free(self, variant, coords_xy):
        m = len(coords_xy)
        if m == 0:
            return np.zeros(0, dtype=bool)
        t = self.tree()
        if t is None:
            return np.ones(m, dtype=bool)

        keep_mask = np.ones(m, dtype=bool)
        if variant.buf_coords is not None:
            all_coords = variant.buf_coords[None, :, :] + coords_xy[:, None, :]
            holes = np.empty((m, 0), dtype=object)
            cands = lib.polygons(lib.linearrings(all_coords, _HANDLE_ALLOW), holes)
            pairs = t.query(cands, predicate="intersects")
            if pairs.size > 0:
                keep_mask[pairs[0]] = False
            return keep_mask

        for i in range(m):
            cand = translate(variant.buf_poly, xoff=float(coords_xy[i, 0]), yoff=float(coords_xy[i, 1]))
            if len(t.query(cand, predicate="intersects")) > 0:
                keep_mask[i] = False
        return keep_mask

    def slide_x_left(self, variant, x, y, tol=FINE_SLIDE_TOL):
        xmin = EDGE_EPS
        if x <= xmin + tol:
            return xmin if self.is_free(variant, xmin, y) else x
        if not self.placed_bufs:
            return xmin

        self._sync_pb()
        bx0, by0, bx1, by1 = variant.buf_bounds
        sx0, sy0, sx1, sy1 = xmin + bx0, y + by0, x + bx1, y + by1
        idxs = np.flatnonzero(
            (self._pb_x1 >= sx0) & (self._pb_x0 <= sx1)
            & (self._pb_y1 >= sy0) & (self._pb_y0 <= sy1)
        )
        if len(idxs) == 0:
            return xmin

        if len(idxs) > 3:
            order = idxs[np.argsort(-self._pb_x1[idxs])]
            sub = [(self.placed_bufs[int(k)], self.placed_buf_bounds[int(k)]) for k in order]
        else:
            sub = [(self.placed_bufs[int(k)], self.placed_buf_bounds[int(k)]) for k in idxs]

        if not self.is_free_subset(variant, x - tol, y, sub):
            return x
        if self.is_free_subset(variant, xmin, y, sub):
            return xmin

        lo = xmin
        hi = x - tol
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if self.is_free_subset(variant, mid, y, sub):
                hi = mid
            else:
                lo = mid
        return hi

    def slide_y_down(self, variant, x, y, tol=FINE_SLIDE_TOL):
        ymin = EDGE_EPS
        if y <= ymin + tol:
            return ymin if self.is_free(variant, x, ymin) else y
        if not self.placed_bufs:
            return ymin

        self._sync_pb()
        bx0, by0, bx1, by1 = variant.buf_bounds
        sx0, sy0, sx1, sy1 = x + bx0, ymin + by0, x + bx1, y + by1
        idxs = np.flatnonzero(
            (self._pb_x1 >= sx0) & (self._pb_x0 <= sx1)
            & (self._pb_y1 >= sy0) & (self._pb_y0 <= sy1)
        )
        if len(idxs) == 0:
            return ymin

        if len(idxs) > 3:
            order = idxs[np.argsort(-self._pb_y1[idxs])]
            sub = [(self.placed_bufs[int(k)], self.placed_buf_bounds[int(k)]) for k in order]
        else:
            sub = [(self.placed_bufs[int(k)], self.placed_buf_bounds[int(k)]) for k in idxs]

        if not self.is_free_subset(variant, x, y - tol, sub):
            return y
        if self.is_free_subset(variant, x, ymin, sub):
            return ymin

        lo = ymin
        hi = y - tol
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if self.is_free_subset(variant, x, mid, sub):
                hi = mid
            else:
                lo = mid
        return hi

    def compact_2d(self, variant, x, y, x_first=True, rounds=2, tol=FINE_SLIDE_TOL):
        cx, cy = x, y
        for _ in range(rounds):
            if x_first:
                nx = self.slide_x_left(variant, cx, cy, tol=tol)
                ny = self.slide_y_down(variant, nx, cy, tol=tol)
            else:
                ny = self.slide_y_down(variant, cx, cy, tol=tol)
                nx = self.slide_x_left(variant, cx, ny, tol=tol)
            if abs(nx - cx) <= tol and abs(ny - cy) <= tol:
                cx, cy = nx, ny
                break
            cx, cy = nx, ny
        return cx, cy

    def neighbor_contact_count(self, variant, x, y):
        if not self.placed_bufs:
            return 0
        self._sync_pb()
        bx0, by0, bx1, by1 = variant.buf_bounds
        pad = 1.2
        qx0, qy0, qx1, qy1 = bx0 + x - pad, by0 + y - pad, bx1 + x + pad, by1 + y + pad
        cnt = int(np.count_nonzero(
            (self._pb_x1 >= qx0) & (self._pb_x0 <= qx1)
            & (self._pb_y1 >= qy0) & (self._pb_y0 <= qy1)
        ))
        return min(5, cnt)


def _collect_shared_anchors(state, portrait=False):
    if not state.placed_items:
        return None
    bounds = np.asarray(state.placed_bounds, dtype=np.float64)
    px0, py0, px1, py1 = bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3]
    pockets = (
        np.asarray(state.placed_pockets, dtype=np.float64)
        if state.placed_pockets
        else np.empty((0, 2), dtype=np.float64)
    )
    if portrait:
        thresh = state.current_used_y - 600.0
        frontier_mask = py1 >= thresh
    else:
        thresh = state.current_used_x - 600.0
        frontier_mask = px1 >= thresh
    frontier_idxs = np.flatnonzero(frontier_mask)
    if len(frontier_idxs) > 16:
        frontier_idxs = frontier_idxs[-16:]
    f_keys = []
    for idx in frontier_idxs:
        f_keys.extend(state.placed_keys[int(idx)])
    keys_arr = np.asarray(f_keys, dtype=np.float64) if f_keys else np.empty((0, 2), dtype=np.float64)

    active_xmax = state.length - EDGE_EPS if portrait else min(state.length - EDGE_EPS, state.current_used_x + CLEARANCE + 1.0)
    active_ymax = min(state.width - EDGE_EPS, state.current_used_y + CLEARANCE + 1.0) if portrait else state.width - EDGE_EPS
    ys_grid = np.linspace(EDGE_EPS, active_ymax, 18)
    xs_grid = np.linspace(EDGE_EPS, active_xmax, 16)
    gx, gy = np.meshgrid(xs_grid, ys_grid)
    grid_x = gx.ravel()
    grid_y = gy.ravel()
    if not portrait and len(px1) > 0:
        recent_rx = px1[-10:] + CLEARANCE
        gx2, gy2 = np.meshgrid(recent_rx, ys_grid[::2])
        grid_x = np.concatenate([grid_x, gx2.ravel()])
        grid_y = np.concatenate([grid_y, gy2.ravel()])

    return px0, py0, px1, py1, pockets, keys_arr, grid_x, grid_y


def generate_candidates(state, variant, shared, wy=0.15, portrait=False, rng=None, jitter=0.0):
    pw, ph = variant.pw, variant.ph
    xmin = EDGE_EPS
    xmax = state.length - pw - EDGE_EPS
    ymin = EDGE_EPS
    ymax = state.width - ph - EDGE_EPS
    if xmin > xmax or ymin > ymax:
        return np.empty((0, 2), dtype=np.float64)

    if shared is None:
        pts = [(xmin, ymin)]
        if portrait:
            pts.append((xmax, ymin))
        else:
            pts.append((xmin, ymax))
        return np.asarray(pts, dtype=np.float64)

    px0, py0, px1, py1, pockets, keys_arr, grid_x, grid_y = shared
    if portrait:
        active_xmax = xmax
        active_ymax = min(ymax, state.current_used_y + CLEARANCE + 1.0)
    else:
        active_xmax = min(xmax, state.current_used_x + CLEARANCE + 1.0)
        active_ymax = ymax

    cy_mid = 0.5 * (py0 + py1 - ph)
    rx = px1 + CLEARANCE
    lx = px0 - pw - CLEARANCE
    ty = py1 + CLEARANCE
    by = py0 - ph - CLEARANCE

    xs_list = [
        np.array([xmin, xmin, min(xmax, state.current_used_x + CLEARANCE) if not portrait else xmin]),
        rx, rx, rx, rx,
        px0, px1 - pw,
        px0, px1 - pw,
        lx, lx,
        grid_x,
    ]
    ys_list = [
        np.array([ymin, ymax, ymin if not portrait else min(ymax, state.current_used_y + CLEARANCE)]),
        py0, py1 - ph, cy_mid, ty,
        ty, ty,
        by, by,
        py0, py1 - ph,
        grid_y,
    ]

    if len(pockets) > 0:
        pkx = pockets[:, 0]
        pky = pockets[:, 1]
        xs_list.extend([pkx - 0.5 * pw, pkx, pkx - pw])
        ys_list.extend([pky - 0.5 * ph, pky - 0.5 * ph, pky - 0.5 * ph])

    if len(keys_arr) > 0:
        mv = np.asarray(variant.key_verts[:4], dtype=np.float64)
        dx = keys_arr[:, 0:1] - mv[None, :, 0]
        dy = keys_arr[:, 1:2] - mv[None, :, 1]
        xs_list.extend([(dx + CLEARANCE).ravel(), dx.ravel()])
        ys_list.extend([dy.ravel(), (dy + CLEARANCE).ravel()])

    all_x = np.concatenate(xs_list)
    all_y = np.concatenate(ys_list)

    valid = (all_x >= xmin) & (all_x <= active_xmax) & (all_y >= ymin) & (all_y <= active_ymax)
    all_x = all_x[valid]
    all_y = all_y[valid]
    if len(all_x) == 0:
        return np.empty((0, 2), dtype=np.float64)

    bx = (all_x * 0.33).astype(np.int64)
    by_i = (all_y * 0.33).astype(np.int64)
    keys_dedup = (bx << 24) ^ by_i
    _, uniq_idx = np.unique(keys_dedup, return_index=True)
    pts = np.column_stack([all_x[uniq_idx], all_y[uniq_idx]])

    if portrait:
        sort_k = (pts[:, 1] + ph) + wy * (pts[:, 0] + pw)
    else:
        sort_k = (pts[:, 0] + pw) + wy * (pts[:, 1] + ph)
    if jitter > 0.0 and rng is not None:
        sort_k = sort_k + np.asarray([rng.random() * jitter for _ in range(len(pts))], dtype=np.float64)
    return pts[np.argsort(sort_k, kind="mergesort")]


def score_placement(state, variant, x, y, wy=0.15, portrait=False):
    x1 = x + variant.pw
    y1 = y + variant.ph
    if portrait:
        frontier_pen = 0.28 * max(0.0, y1 - state.current_used_y)
        base = y1 + wy * x1 + 0.02 * x
    else:
        frontier_pen = 0.28 * max(0.0, x1 - state.current_used_x)
        base = x1 + wy * y1 + 0.02 * y

    bonus = 0.0
    if x <= EDGE_EPS + 0.25:
        bonus += 4.5
    if y <= EDGE_EPS + 0.25:
        bonus += 3.5
    elif y1 >= state.width - EDGE_EPS - 0.25:
        bonus += 2.5
    bonus += 1.4 * state.neighbor_contact_count(variant, x, y)
    return base + frontier_pen - bonus


def find_best_placements(
    state,
    piece_type,
    wy=0.15,
    portrait=False,
    rng=None,
    jitter=0.0,
    top_k=3,
    deadline=None,
):
    if not piece_type.variants:
        return []

    variants = list(piece_type.variants)
    if rng is not None and jitter > 0.0:
        rng.shuffle(variants)
    elif portrait:
        variants.sort(key=lambda v: (v.ph, v.pw))
    else:
        variants.sort(key=lambda v: (v.pw, v.ph))

    shared = _collect_shared_anchors(state, portrait=portrait)
    angle_winners = []
    best_overall_edge = float("inf")

    for variant in variants:
        if deadline is not None and time.perf_counter() >= deadline:
            break

        cands = generate_candidates(
            state, variant, shared, wy=wy, portrait=portrait, rng=rng, jitter=jitter
        )
        if len(cands) == 0:
            continue

        if best_overall_edge < float("inf"):
            limit = best_overall_edge + (140.0 if portrait else 160.0)
            keep = ((cands[:, 1] + variant.ph) <= limit) if portrait else ((cands[:, 0] + variant.pw) <= limit)
            cands = cands[keep]
            if len(cands) == 0:
                continue

        if state.placed_items:
            cands = cands[state.occ_prefilter(variant, cands)]
            if len(cands) == 0:
                continue

        valid_pool = []
        start = 0
        n_cands = len(cands)
        b_sizes = (16, 40, 88, 160)
        b_idx = 0
        while start < n_cands:
            bs = b_sizes[b_idx] if b_idx < len(b_sizes) else 192
            b_idx += 1
            batch = cands[start : start + bs]
            start += bs
            mask = state.batch_filter_free(variant, batch)
            hits = batch[mask]
            if len(hits) > 0:
                for pt in hits:
                    valid_pool.append((float(pt[0]), float(pt[1])))
                break

        if not valid_pool:
            continue

        vx0, vy0 = valid_pool[0]
        v_edge0 = (vy0 + variant.ph) if portrait else (vx0 + variant.pw)
        if v_edge0 > best_overall_edge + 120.0:
            continue

        to_slide = [(vx0, vy0)]
        band0 = int((vx0 if portrait else vy0) / 160.0)
        for cx, cy in valid_pool[1:]:
            band = int((cx if portrait else cy) / 160.0)
            c_edge = (cy + variant.ph) if portrait else (cx + variant.pw)
            if band != band0 and c_edge <= v_edge0 + 60.0:
                to_slide.append((cx, cy))
                break

        best_v = None
        for cx, cy in to_slide:
            sx, sy = state.compact_2d(
                variant, cx, cy, x_first=(not portrait), rounds=1, tol=COARSE_SLIDE_TOL
            )
            sc = score_placement(state, variant, sx, sy, wy=wy, portrait=portrait)
            if best_v is None or sc < best_v[0]:
                best_v = (sc, variant, sx, sy)

        if best_v is not None:
            sc, var, sx, sy = best_v
            angle_winners.append((sc, var, sx, sy))
            edge = (sy + var.ph) if portrait else (sx + var.pw)
            if edge < best_overall_edge:
                best_overall_edge = edge

    if not angle_winners:
        return []

    angle_winners.sort(key=lambda item: item[0])

    refined = []
    for idx, (sc, var, sx, sy) in enumerate(angle_winners[: max(1, top_k)]):
        sx, sy = state.compact_2d(var, sx, sy, x_first=(not portrait), rounds=2, tol=FINE_SLIDE_TOL)
        sc = score_placement(state, var, sx, sy, wy=wy, portrait=portrait)
        if idx == 0 and (deadline is None or time.perf_counter() < deadline):
            rx, ry = state.compact_2d(var, sx, sy, x_first=portrait, rounds=2, tol=FINE_SLIDE_TOL)
            rsc = score_placement(state, var, rx, ry, wy=wy, portrait=portrait)
            if rsc < sc:
                sc, sx, sy = rsc, rx, ry
            for delta in (-4.0, 4.0):
                if portrait:
                    tx = sx + delta
                    if state.is_free(var, tx, sy):
                        nx, ny = state.compact_2d(var, tx, sy, x_first=False, rounds=2, tol=FINE_SLIDE_TOL)
                        nsc = score_placement(state, var, nx, ny, wy=wy, portrait=portrait)
                        if nsc < sc:
                            sc, sx, sy = nsc, nx, ny
                else:
                    ty = sy + delta
                    if state.is_free(var, sx, ty):
                        nx, ny = state.compact_2d(var, sx, ty, x_first=True, rounds=2, tol=FINE_SLIDE_TOL)
                        nsc = score_placement(state, var, nx, ny, wy=wy, portrait=portrait)
                        if nsc < sc:
                            sc, sx, sy = nsc, nx, ny
        refined.append((sc, var, sx, sy))

    refined.sort(key=lambda item: item[0])
    return refined[:top_k]


def order_piece_list(piece_list, mode, rng):
    ordered = list(piece_list)
    if mode == 0:
        ordered.sort(key=lambda p: (p.area, p.max_dim), reverse=True)
    elif mode == 1:
        ordered.sort(key=lambda p: (p.max_dim, p.area), reverse=True)
    elif mode == 2:
        ordered.sort(key=lambda p: (p.concavity, p.area), reverse=True)
    elif mode == 3:
        ordered.sort(key=lambda p: (p.area + 1.5 * p.concavity, p.max_dim), reverse=True)
    elif mode == 4:
        ordered.sort(key=lambda p: (p.area * p.aspect, p.area), reverse=True)
    elif mode == 5:
        ordered.sort(key=lambda p: (p.area * (0.65 + 0.7 * rng.random())), reverse=True)
    elif mode == 6:
        ordered.sort(key=lambda p: (p.max_dim * (0.65 + 0.7 * rng.random())), reverse=True)
    else:
        rng.shuffle(ordered)
    return ordered


def _pack_set_with_backtrack(
    state,
    set_pieces,
    set_id,
    wy,
    portrait,
    rng,
    jitter,
    deadline,
    max_bt_steps=6,
):
    n = len(set_pieces)

    def try_sequence(seq):
        cp = state.checkpoint()
        placed_stack = []
        idx = 0
        bt_used = 0
        while idx < n:
            if time.perf_counter() >= deadline:
                state.rollback(cp)
                return False, idx
            piece = seq[idx]
            cands = find_best_placements(
                state,
                piece,
                wy=wy,
                portrait=portrait,
                rng=rng,
                jitter=jitter,
                top_k=3,
                deadline=deadline,
            )
            if cands:
                _, var, x, y = cands[0]
                state.add(piece, var, x, y, set_id)
                placed_stack.append((piece, cands, 0))
                idx += 1
            else:
                recovered = False
                if bt_used < max_bt_steps and len(placed_stack) >= 1 and idx >= max(1, n - 4):
                    back_limit = min(3, len(placed_stack))
                    for depth in range(1, back_limit + 1):
                        if time.perf_counter() >= deadline:
                            break
                        target_pos = idx - depth
                        p_target, alts, cur_alt_idx = placed_stack[target_pos]
                        if cur_alt_idx + 1 < len(alts):
                            bt_used += 1
                            next_alt_idx = cur_alt_idx + 1
                            state.rollback(cp)
                            for k in range(target_pos):
                                pk, ak, aik = placed_stack[k]
                                _, vk, xk, yk = ak[aik]
                                state.add(pk, vk, xk, yk, set_id)
                            _, v_alt, x_alt, y_alt = alts[next_alt_idx]
                            state.add(p_target, v_alt, x_alt, y_alt, set_id)
                            del placed_stack[target_pos:]
                            placed_stack.append((p_target, alts, next_alt_idx))
                            idx = target_pos + 1
                            recovered = True
                            break
                if not recovered:
                    state.rollback(cp)
                    return False, idx
        return True, n

    ok, fail_idx = try_sequence(set_pieces)
    if ok:
        return True

    if fail_idx >= max(1, n // 2):
        promoted = [set_pieces[fail_idx]] + set_pieces[:fail_idx] + set_pieces[fail_idx + 1 :]
        ok, _ = try_sequence(promoted)
        if ok:
            return True

        for _ in range(2):
            if time.perf_counter() >= deadline:
                break
            alt_seq = list(set_pieces)
            rng.shuffle(alt_seq)
            ok, _ = try_sequence(alt_seq)
            if ok:
                return True

    return False


def _state_to_placements(state, piece_order=None):
    if piece_order:
        ordered_items = sorted(
            state.placed_items,
            key=lambda item: (int(item[4]), piece_order.get(item[0].piece_id, 10**9)),
        )
    else:
        ordered_items = sorted(
            state.placed_items,
            key=lambda item: (int(item[4]), item[0].piece_id),
        )
    placements = []
    for piece_type, variant, x, y, set_id in ordered_items:
        if piece_type.kind == "circle":
            ox, oy = variant.circle_offset if variant.circle_offset is not None else (piece_type.radius, piece_type.radius)
            rec = {
                "set_id": int(set_id),
                "piece_id": piece_type.piece_id,
                "center": [round(float(x + ox), 6), round(float(y + oy), 6)],
            }
        else:
            pts = variant.verts + np.array([x, y], dtype=np.float64)
            rec = {
                "set_id": int(set_id),
                "piece_id": piece_type.piece_id,
                "vertices": [[round(float(px), 6), round(float(py), 6)] for px, py in pts],
            }
        placements.append(rec)
    return placements


def _verify_exact_solution(placements, piece_types_map, length, width):
    """Exact verification using polygons and circles to guarantee >= 1.000 mm clearance."""
    items = []
    search_geoms = []
    min_gap = 1.05
    border_gap = 1.02
    for rec in placements:
        pt = piece_types_map[rec["piece_id"]]
        if pt.kind == "poly":
            if "vertices" not in rec:
                return False
            poly = Polygon(rec["vertices"])
            if not poly.is_valid:
                return False
            x0, y0, x1, y1 = poly.bounds
            if x0 < border_gap or y0 < border_gap or x1 > length - border_gap or y1 > width - border_gap:
                return False
            items.append(("poly", poly, 0.0, (x0, y0, x1, y1)))
            search_geoms.append(poly)
        else:
            if "center" not in rec or len(rec["center"]) != 2:
                return False
            cx, cy = float(rec["center"][0]), float(rec["center"][1])
            r = pt.radius
            x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
            if x0 < border_gap or y0 < border_gap or x1 > length - border_gap or y1 > width - border_gap:
                return False
            items.append(("circle", Point(cx, cy), r, (x0, y0, x1, y1)))
            search_geoms.append(box(x0, y0, x1, y1))

    if len(items) < 2:
        return True
    tree = STRtree(search_geoms)
    q_pad = min_gap + 0.05
    for i, (ki, gi, ri, (x0, y0, x1, y1)) in enumerate(items):
        for j in tree.query(box(x0 - q_pad, y0 - q_pad, x1 + q_pad, y1 + q_pad)):
            j = int(j)
            if j <= i:
                continue
            kj, gj, rj, _ = items[j]
            if ki == "poly" and kj == "poly":
                d = gi.distance(gj)
            elif ki == "circle" and kj == "circle":
                d = gi.distance(gj) - ri - rj
            elif ki == "circle":
                d = gi.distance(gj) - ri
            else:
                d = gj.distance(gi) - rj
            if d < min_gap:
                return False
    return True


def _pack_incremental(piece_list, length, width, deadline, seed, order_mode, wy, portrait, batch_sets=1, piece_order=None):
    rng = random.Random(seed)
    state = PackingState(length, width)
    set_id = 1
    jitter = 18.0 if order_mode >= 5 else 0.0

    while time.perf_counter() < deadline:
        batch_pieces = []
        for _ in range(batch_sets):
            batch_pieces.extend(piece_list)
        ordered = order_piece_list(batch_pieces, order_mode, rng)
        cp = state.checkpoint()

        if batch_sets == 1:
            ok = _pack_set_with_backtrack(
                state, ordered, set_id, wy, portrait, rng, jitter, deadline
            )
            if not ok:
                break
            set_id += 1
        else:
            ok = True
            for piece in ordered:
                if time.perf_counter() >= deadline:
                    ok = False
                    break
                cands = find_best_placements(
                    state, piece, wy=wy, portrait=portrait, rng=rng, jitter=jitter, top_k=1, deadline=deadline
                )
                if not cands:
                    ok = False
                    break
                _, var, x, y = cands[0]
                state.add(piece, var, x, y, set_id)
            if not ok:
                state.rollback(cp)
                batch_sets = 1
                continue
            start_idx = cp[0]
            counters = {}
            for pos in range(start_idx, len(state.placed_items)):
                pt, var, px, py, _ = state.placed_items[pos]
                cnt = counters.get(pt.piece_id, 0)
                counters[pt.piece_id] = cnt + 1
                sid = set_id + (cnt // pt.quantity)
                state.placed_items[pos] = (pt, var, px, py, sid)
            set_id += batch_sets

    used_x = state.current_used_x
    return set_id - 1, used_x, _state_to_placements(state, piece_order=piece_order)


def _pack_pooled_target(piece_list, n_sets, length, width, deadline, seed, order_mode, wy, portrait, piece_order=None):
    if n_sets <= 0:
        return False, 0.0, []
    rng = random.Random(seed)
    state = PackingState(length, width)
    all_pieces = []
    for _ in range(n_sets):
        all_pieces.extend(piece_list)

    ordered = order_piece_list(all_pieces, order_mode, rng)
    jitter = 15.0 if order_mode >= 5 else 0.0
    counters = {}

    for piece in ordered:
        if time.perf_counter() >= deadline:
            return False, 0.0, []
        cands = find_best_placements(
            state, piece, wy=wy, portrait=portrait, rng=rng, jitter=jitter, top_k=1, deadline=deadline
        )
        if not cands:
            return False, 0.0, []
        _, var, x, y = cands[0]
        cnt = counters.get(piece.piece_id, 0)
        counters[piece.piece_id] = cnt + 1
        sid = 1 + (cnt // piece.quantity)
        state.add(piece, var, x, y, sid)

    return True, state.current_used_x, _state_to_placements(state, piece_order=piece_order)


def optimize_nesting(
    problem,
    time_limit_sec=10.0,
    seed=42,
    verbose=False,
    solver_mode=DEFAULT_MODE,
    raster_res=None,
):
    started = time.perf_counter()
    # Leave a small safety margin for final verification/serialization
    effective_limit = max(0.05, float(time_limit_sec) - 0.05)
    deadline = started + effective_limit

    length = float(problem.get("L", 6000.0))
    width = float(problem.get("W", 1500.0))
    portrait = width > length

    piece_types = [build_piece_type(spec, length, width) for spec in problem.get("pieces", [])]
    piece_types_map = {pt.piece_id: pt for pt in piece_types}
    piece_order = {pt.piece_id: idx for idx, pt in enumerate(piece_types)}

    piece_list = []
    for pt in piece_types:
        if not pt.variants:
            return {
                "sets_placed": 0,
                "placements": [],
                "attempts": 0,
                "used_width": 0.0,
                "elapsed": time.perf_counter() - started,
            }
        piece_list.extend([pt] * pt.quantity)

    if not piece_list:
        return {
            "sets_placed": 0,
            "placements": [],
            "attempts": 0,
            "used_width": 0.0,
            "elapsed": time.perf_counter() - started,
        }

    set_area = sum(pt.area for pt in piece_list)
    theo_ub = int((length * width) // max(1e-6, set_area))

    best_sets = -1
    best_used_x = float("inf")
    best_placements = []
    attempt = 0

    wy_choices = (0.15, 0.08, 0.25, 0.12, 0.20)
    order_modes = (0, 2, 1, 3, 4, 5, 6, 7)
    raster_policies = (2, 0, 1, 3, 4)

    use_raster = solver_mode in ("raster", "hybrid")
    use_vector = solver_mode in ("vector", "hybrid")
    res_list = (float(raster_res),) if raster_res is not None else RASTER_RES_SCHEDULE
    raster_cache = {}
    raster_attempt = 0
    vector_attempt = 0

    def get_raster_data(res_val):
        if res_val not in raster_cache:
            raster_cache[res_val] = build_raster_catalog(
                piece_types, length, width, res=res_val, portrait=portrait
            )
        return raster_cache[res_val]

    while time.perf_counter() < deadline:
        # Trong chế độ hybrid: xen kẽ Raster thuần và Vector để tận dụng điểm mạnh của cả hai
        if use_raster and use_vector:
            run_raster_now = (attempt % 2 == 0)
        else:
            run_raster_now = use_raster

        if run_raster_now:
            r_res = res_list[raster_attempt % len(res_list)]
            r_mode = order_modes[raster_attempt % len(order_modes)]
            r_policy = raster_policies[raster_attempt % len(raster_policies)]
            cur_seed = int(seed) + attempt * 7919 + 131
            raster_catalog, r_pad = get_raster_data(r_res)
            if any(not raster_catalog.get(pt.piece_id) for pt in piece_types):
                raster_attempt += 1
                attempt += 1
                continue

            if time.perf_counter() >= deadline:
                break

            try_r_pooled = (
                raster_attempt >= 1
                and best_sets >= 1
                and best_sets < theo_ub
                and (raster_attempt % 3 == 2)
            )
            raster_attempt += 1

            if try_r_pooled:
                target = best_sets + 1
                while target <= theo_ub and time.perf_counter() < deadline:
                    ok, used_x, result = _pack_raster_pooled_target(
                        piece_list,
                        raster_catalog,
                        r_pad,
                        r_res,
                        target,
                        length,
                        width,
                        deadline,
                        cur_seed + target,
                        r_mode,
                        r_policy,
                        portrait,
                        piece_order=piece_order,
                    )
                    attempt += 1
                    if ok and _verify_exact_solution(result, piece_types_map, length, width):
                        if (target > best_sets) or (target == best_sets and used_x < best_used_x):
                            best_sets = target
                            best_used_x = used_x
                            best_placements = result
                            if verbose:
                                print(
                                    f"Attempt {attempt} [raster-pooled res={r_res} m={r_mode} p={r_policy}]: "
                                    f"{best_sets} sets | {len(result)} pieces | max_x={used_x:.2f} [BEST]",
                                    flush=True,
                                )
                        target += 1
                    else:
                        break
                continue

            batch_sets = 1 if (raster_attempt % 4 != 0) else 2
            n_sets, used_x, result = _pack_raster_incremental(
                piece_list,
                raster_catalog,
                r_pad,
                r_res,
                length,
                width,
                deadline,
                cur_seed,
                r_mode,
                r_policy,
                portrait,
                batch_sets=batch_sets,
                piece_order=piece_order,
            )
            attempt += 1

            if n_sets > 0 and (
                (n_sets > best_sets) or (n_sets == best_sets and used_x < best_used_x)
            ):
                if _verify_exact_solution(result, piece_types_map, length, width):
                    best_sets = n_sets
                    best_used_x = used_x
                    best_placements = result
                    if verbose:
                        print(
                            f"Attempt {attempt} [raster-inc res={r_res} b={batch_sets} m={r_mode} p={r_policy}]: "
                            f"{n_sets} sets | {len(result)} pieces | max_x={used_x:.2f} [BEST]",
                            flush=True,
                        )
            continue

        # --- Pha Vector ---
        mode = order_modes[vector_attempt % len(order_modes)]
        wy = wy_choices[vector_attempt % len(wy_choices)]
        cur_seed = int(seed) + attempt * 7919

        try_pooled = (
            vector_attempt >= 2
            and best_sets >= 1
            and best_sets < theo_ub
            and (vector_attempt % 3 == 2)
        )
        vector_attempt += 1

        if try_pooled:
            target = best_sets + 1
            while target <= theo_ub and time.perf_counter() < deadline:
                ok, used_x, result = _pack_pooled_target(
                    piece_list, target, length, width, deadline, cur_seed + target, mode, wy, portrait, piece_order=piece_order
                )
                attempt += 1
                if ok and _verify_exact_solution(result, piece_types_map, length, width):
                    if (target > best_sets) or (target == best_sets and used_x < best_used_x):
                        best_sets = target
                        best_used_x = used_x
                        best_placements = result
                        if verbose:
                            print(
                                f"Attempt {attempt} [vector-pooled]: {best_sets} sets | "
                                f"{len(result)} pieces | max_x={used_x:.2f} [BEST]",
                                flush=True,
                            )
                    target += 1
                else:
                    break
            continue

        batch_sets = 1 if (vector_attempt % 4 != 0) else 2
        n_sets, used_x, result = _pack_incremental(
            piece_list, length, width, deadline, cur_seed, mode, wy, portrait, batch_sets=batch_sets, piece_order=piece_order
        )
        attempt += 1

        if n_sets > 0 and (
            (n_sets > best_sets) or (n_sets == best_sets and used_x < best_used_x)
        ):
            if _verify_exact_solution(result, piece_types_map, length, width):
                best_sets = n_sets
                best_used_x = used_x
                best_placements = result
                if verbose:
                    print(
                        f"Attempt {attempt} [vector-inc b={batch_sets} m={mode}]: {n_sets} sets | "
                        f"{len(result)} pieces | max_x={used_x:.2f} [BEST]",
                        flush=True,
                    )

    if best_sets < 0:
        best_sets = 0
        best_used_x = 0.0

    elapsed = time.perf_counter() - started
    return {
        "sets_placed": best_sets,
        "placements": best_placements,
        "attempts": attempt,
        "used_width": best_used_x,
        "elapsed": elapsed,
    }


def solve(data, time_limit=10.0, seed=42, solver_mode=DEFAULT_MODE, raster_res=None):
    """Benchmark runner entrypoint: accepts parsed JSON dict and returns {'placements': [...]}."""
    result = optimize_nesting(
        data,
        time_limit_sec=time_limit,
        seed=seed,
        verbose=False,
        solver_mode=solver_mode,
        raster_res=raster_res,
    )
    return {"placements": result["placements"]}


def solve_file(input_path, output_path, time_limit_sec=110.0, solver_mode=DEFAULT_MODE, raster_res=None):
    with open(input_path, "r", encoding="utf-8") as f:
        problem = json.load(f)

    length = float(problem.get("L", 6000.0))
    width = float(problem.get("W", 1500.0))
    qty_per_set = sum(int(p.get("quantity", 1)) for p in problem.get("pieces", []))

    print(f"Fabric: {length:g} x {width:g} mm | Pieces per set: {qty_per_set} | Mode: {solver_mode}")
    print("Starting nesting optimizer (Vector + Pure Bit-Parallel Raster)...", flush=True)

    result = optimize_nesting(
        problem,
        time_limit_sec=float(time_limit_sec),
        seed=42,
        verbose=True,
        solver_mode=solver_mode,
        raster_res=raster_res,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"placements": result["placements"]}, f, ensure_ascii=False, indent=2)

    print("\n========== FINAL RESULT ==========")
    print(f"Complete sets: {result['sets_placed']}")
    print(f"Total pieces: {len(result['placements'])}")
    print(f"Attempts: {result['attempts']}")
    print(f"max_x: {result['used_width']:.2f} mm")
    print(f"Elapsed: {result['elapsed']:.2f}s")
    print(f"Output: {output_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input JSON, e.g. data/set_000000.json")
    parser.add_argument("output", help="Output JSON, e.g. output/output_new.json")
    parser.add_argument("--time", type=float, default=110.0)
    parser.add_argument("--mode", choices=("hybrid", "raster", "vector"), default=DEFAULT_MODE)
    parser.add_argument("--raster-res", type=float, default=None, help="Override raster resolution in mm/px (e.g. 2.0)")
    args = parser.parse_args()
    solve_file(args.input, args.output, args.time, solver_mode=args.mode, raster_res=args.raster_res)
