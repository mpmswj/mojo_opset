"""Ascend 950 SIMT provider for learned position-table interpolation."""

import torch
import triton
import triton.language as tl

from mojo_opset.kernels._npu_triton_utils import get_num_cores
from mojo_opset.kernels._npu_vision_pos_embed_interp import _bilinear_value
from mojo_opset.kernels._npu_vision_pos_embed_interp import _grid_neighbors
from mojo_opset.kernels._npu_vision_pos_embed_interp import _load_grid
from mojo_opset.kernels._npu_vision_pos_embed_interp import _position_neighbors
from mojo_opset.kernels._npu_vision_pos_embed_interp import _scale
from mojo_opset.kernels._npu_vision_pos_embed_interp import launch


@triton.jit
def _interpolate_grid(
    embed_ptr,
    output_ptr,
    t,
    h,
    w,
    hs,
    ws,
    row_start,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    GROUP: tl.constexpr,
    FULL_TILES: tl.constexpr,
    SINGLE_FRAME: tl.constexpr,
    UNIT_WIDTH: tl.constexpr,
):
    groups: tl.constexpr = triton.cdiv(D, C * GROUP)
    pixels = h * w
    tiles = tl.cdiv(pixels, R) * groups
    dtype: tl.constexpr = output_ptr.dtype.element_ty
    index_type: tl.constexpr = tl.int32 if FULL_TILES else tl.int64
    store_stride = pixels.to(index_type) * D

    for tile_id in range(tl.program_id(0), tiles, tl.num_programs(0)):
        tile = tile_id.to(tl.uint32)
        pixel = tile // groups * R + tl.arange(0, R).to(tl.uint32)
        feature_group = tile % groups
        if UNIT_WIDTH:
            i00, i01, i10, i11, w00, w01, w10, w11 = _position_neighbors(pixel, G, hs, 1.0, G, M)
        else:
            i00, i01, i10, i11, w00, w01, w10, w11 = _position_neighbors(pixel, w.to(tl.uint32), hs, ws, G, M)
        w00, w01, w10, w11 = w00[:, None], w01[:, None], w10[:, None], w11[:, None]
        p00 = embed_ptr + i00[:, None] * S0
        p01 = embed_ptr + i01[:, None] * S0
        p10 = embed_ptr + i10[:, None] * S0
        p11 = embed_ptr + i11[:, None] * S0
        output_rows = (tl.cast(row_start, index_type) + pixel.to(index_type))[:, None] * D

        # Reuse coordinates across the feature tiles assigned to this program.
        for part in tl.range(GROUP, loop_unroll_factor=GROUP):
            feature = (feature_group * GROUP + part) * C + tl.arange(0, C).to(tl.uint32)
            mask = tl.full((R, C), True, tl.int1)
            if not FULL_TILES:
                mask = mask & (pixel[:, None] < pixels)
            if D % (GROUP * C):
                mask = mask & (feature[None, :] < D)
            columns = feature[None, :] * S1
            e00 = tl.load(p00 + columns, mask, 0)
            e01 = tl.load(p01 + columns, mask, 0)
            e10 = tl.load(p10 + columns, mask, 0)
            e11 = tl.load(p11 + columns, mask, 0)
            value = _bilinear_value(e00, e01, e10, e11, w00, w01, w10, w11, dtype)
            output = output_ptr + output_rows + feature[None, :]
            tl.store(output, value, mask)
            if not SINGLE_FRAME:
                for frame in range(1, t):
                    tl.store(output + frame * store_stride, value, mask)


@triton.jit
def _pair_channels(
    top,
    bottom,
    right_top,
    right_bottom,
    dst,
    features,
    same,
    first_weights,
    second_weights,
    D: tl.constexpr,
    C: tl.constexpr,
    start,
    COUNT: tl.constexpr,
):
    # Load up to two channel blocks at a time. The even output column is
    # before the final input column, so its right neighbor is D elements away.
    samples = ()
    for k in tl.static_range(COUNT):
        f = features + (start + k) * C
        samples += (
            (
                tl.load(top + f),
                tl.load(top + f + D),
                tl.load(bottom + f),
                tl.load(bottom + f + D),
                tl.load(right_top + f),
                tl.load(right_bottom + f),
            ),
        )
    first = ()
    for k in tl.static_range(COUNT):
        top_left, top_mid, bottom_left, bottom_mid, top_right, bottom_right = samples[k]
        mid_top = tl.where(same, top_left, top_mid)
        mid_bottom = tl.where(same, bottom_left, bottom_mid)
        first += (
            _bilinear_value(
                top_left,
                top_mid,
                bottom_left,
                bottom_mid,
                first_weights[0],
                first_weights[1],
                first_weights[2],
                first_weights[3],
                tl.bfloat16,
            ),
        )
        second = _bilinear_value(
            mid_top,
            top_right,
            mid_bottom,
            bottom_right,
            second_weights[0],
            second_weights[1],
            second_weights[2],
            second_weights[3],
            tl.bfloat16,
        )
        tl.store(dst + (features + (start + k) * C) + D, second)
    for k in tl.static_range(COUNT):
        tl.store(dst + (features + (start + k) * C), first[k])


@triton.jit(do_not_specialize=["shape", "hs", "ws"])
def _split_pairs_kernel(
    embed_ptr, output_ptr, shape, hs, ws, G: tl.constexpr, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr
):
    tiles = (shape >> 12) & 4095
    tail = shape >> 24
    w = shape & 4095
    width = w.to(tl.uint32)
    main = tiles - tail
    half: tl.constexpr = D // C // 2
    # The last wave uses a second program for the high channels of each tile.
    for task in range(tl.program_id(0), main + tail * 2, tl.num_programs(0)):
        second = task >= tiles
        tile = tl.where(second, task - tail, task)
        start = tile.to(tl.uint32) * R
        # The packed tile count bounds start below 65536. The half-pixel
        # bias keeps the quotient away from rounding boundaries at row starts.
        row = ((start.to(tl.float32) + 0.5) / w.to(tl.float32)).to(tl.uint32)
        col = start - row * width + tl.arange(0, R // 2).to(tl.uint32) * 2
        pair = row // 2 * width + col + row % 2
        i00, _, i10, _, a0, a1, a2, a3 = _grid_neighbors(row, col, hs, ws, G)
        j00, j01, _, _, b0, b1, b2, b3 = _grid_neighbors(row, col + 1, hs, ws, G)
        same = (j00 == i00)[:, None]
        offset = tl.where(second, half + 1, 0).to(tl.uint32)
        top = embed_ptr + (i00[:, None] * D + offset * C)
        bottom = top + (i10 - i00)[:, None] * D
        shift = (j01 - i00)[:, None] * D
        dst = output_ptr + (2 * pair[:, None] * D + offset * C)
        features = tl.arange(0, C).to(tl.uint32)[None, :]
        first = (a0[:, None], a1[:, None], a2[:, None], a3[:, None])
        other = (b0[:, None], b1[:, None], b2[:, None], b3[:, None])
        # For 4k+1 channel blocks each half takes k pairs. The low half
        # also handles the single middle block. Full tiles do both halves.
        for chunk in tl.static_range(half + 1):
            pos = chunk * 2 if chunk <= half // 2 else chunk * 2 - 1
            if chunk < half // 2 or (chunk == half // 2 and task < tiles) or task < main:
                _pair_channels(
                    top,
                    bottom,
                    top + shift,
                    bottom + shift,
                    dst,
                    features,
                    same,
                    first,
                    other,
                    D,
                    C,
                    pos,
                    1 if chunk == half // 2 else 2,
                )


@triton.jit
def _interpolate_pairs(
    embed_ptr, output_ptr, h, w, hs, ws, G: tl.constexpr, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr
):
    # A full tile stays within one row. Two horizontally adjacent outputs in
    # a 2x2 merge block share at least one column of input when upsampling.
    width = w.to(tl.uint32)
    for task in range(tl.program_id(0), h * w // R, tl.num_programs(0)):
        start = task.to(tl.uint32) * R
        row = start // width
        col = start - row * width + 2 * tl.arange(0, R // 2).to(tl.uint32)
        pair = row // 2 * width + col + row % 2
        i00, i01, i10, i11, a0, a1, a2, a3 = _grid_neighbors(row, col, hs, ws, G)
        j00, j01, _, j11, b0, b1, b2, b3 = _grid_neighbors(row, col + 1, hs, ws, G)
        same = (i00 == j00)[:, None]
        for part in tl.static_range(D // C):
            f = (part * C + tl.arange(0, C).to(tl.uint32))[None, :]
            top = tl.load(embed_ptr + i00[:, None] * D + f)
            bottom = tl.load(embed_ptr + i10[:, None] * D + f)
            mid_top = tl.load(embed_ptr + i01[:, None] * D + f)
            mid_bottom = tl.load(embed_ptr + i11[:, None] * D + f)
            right_top = tl.load(embed_ptr + j01[:, None] * D + f)
            right_bottom = tl.load(embed_ptr + j11[:, None] * D + f)
            first = _bilinear_value(
                top, mid_top, bottom, mid_bottom, a0[:, None], a1[:, None], a2[:, None], a3[:, None], tl.bfloat16
            )
            second = _bilinear_value(
                tl.where(same, top, mid_top),
                right_top,
                tl.where(same, bottom, mid_bottom),
                right_bottom,
                b0[:, None],
                b1[:, None],
                b2[:, None],
                b3[:, None],
                tl.bfloat16,
            )
            output = output_ptr + 2 * pair[:, None] * D + f
            tl.store(output, first)
            tl.store(output + D, second)


@triton.jit(do_not_specialize=["t", "h", "w", "hs", "ws"])
def _single_grid_kernel(
    embed_ptr,
    output_ptr,
    t,
    h,
    w,
    hs,
    ws,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    GROUP: tl.constexpr,
    FULL_TILES: tl.constexpr,
    SINGLE_FRAME: tl.constexpr,
    UNIT_WIDTH: tl.constexpr,
    PAIR: tl.constexpr = False,
):
    if PAIR:
        _interpolate_pairs(embed_ptr, output_ptr, h, w, hs, ws, G, D, R, C)
    else:
        _interpolate_grid(
            embed_ptr,
            output_ptr,
            t,
            h,
            w,
            hs,
            ws,
            0,
            G,
            M,
            D,
            S0,
            S1,
            R,
            C,
            GROUP,
            FULL_TILES,
            SINGLE_FRAME,
            UNIT_WIDTH,
        )


@triton.jit(do_not_specialize=["grid_count"])
def _batch_grid_kernel(
    embed_ptr,
    output_ptr,
    metadata_ptr,
    grid_count,
    G: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    GROUP: tl.constexpr,
    FULL_TILES: tl.constexpr,
    SINGLE_FRAME: tl.constexpr,
    UNIT_WIDTH: tl.constexpr,
):
    for image in range(grid_count):
        t, h, w, hs, ws, row_start = _load_grid(metadata_ptr, image)
        _interpolate_grid(
            embed_ptr,
            output_ptr,
            t,
            h,
            w,
            hs,
            ws,
            row_start,
            G,
            M,
            D,
            S0,
            S1,
            R,
            C,
            GROUP,
            FULL_TILES,
            SINGLE_FRAME,
            UNIT_WIDTH,
        )


@torch.library.custom_op("mojo_npu_triton_a5::vision_pos_embed_interp_batch_fwd", mutates_args=())
def vision_pos_embed_interp_batch_fwd(
    embed_weight: torch.Tensor,
    grids: list[int],
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    hidden = embed_weight.shape[1]
    block_rows, block_cols = 16, 128
    shapes = list(zip(grids[::3], grids[1::3], grids[2::3]))
    large_grid = any(h * w >= 512 for _, h, w in shapes)
    feature_group = 1
    if large_grid and embed_weight.stride(1) == 1:
        feature_group = min(triton.cdiv(hidden, block_cols), 3 if len(shapes) > 1 else 9)
    # Elide spatial masks only when every image fills its last tile and
    # every frame offset in the concatenated output fits a signed index.
    output_elements = hidden * sum(t * h * w for t, h, w in shapes)
    full_tiles = output_elements < 1 << 31 and all(h * w % block_rows == 0 for _, h, w in shapes)
    # At widths up to 2048, FP32 coordinate rounding stays below the gap
    # between the upsampling step and 1. Neighbor floors differ by at most 1.
    options = dict(compile_mode="simt_only", num_warps=16, disable_fma=True, enable_fp_fusion=False)
    if (
        len(shapes) == 1
        and grids[0] == 1
        and m_size == 2
        and num_grid_per_side < grids[2] <= 2048
        and grids[2] % block_rows == 0
        and full_tiles
        and hidden == feature_group * block_cols
        and embed_weight.dtype == dtype == torch.bfloat16
        and embed_weight.is_contiguous()
        and embed_weight.numel() < 1 << 31
    ):
        tiles = grids[1] * grids[2] // block_rows
        if num_grid_per_side > 1 and feature_group >= 5 and feature_group % 4 == 1 and tiles < 4096:
            with torch.npu.device(embed_weight.device):
                cores = get_num_cores()
                tail = tiles % cores
                if tiles > cores and 0 < tail <= min(cores // 2, 127):
                    _, h, w = grids
                    # Keep the two 12-bit sizes and the tail in one runtime i32.
                    shape = (tail << 24) | (tiles << 12) | w
                    output = embed_weight.new_empty((h * w, hidden))
                    _split_pairs_kernel[(cores,)](
                        embed_weight,
                        output,
                        shape,
                        _scale(num_grid_per_side, h),
                        _scale(num_grid_per_side, w),
                        num_grid_per_side,
                        hidden,
                        block_rows,
                        block_cols,
                        **options,
                    )
                    return output
        options["PAIR"] = True
    return launch(
        _single_grid_kernel,
        _batch_grid_kernel,
        embed_weight,
        grids,
        num_grid_per_side,
        m_size,
        dtype,
        block_rows=block_rows,
        block_cols=block_cols,
        feature_group=feature_group,
        FULL_TILES=full_tiles,
        SINGLE_FRAME=all(t == 1 for t, _, _ in shapes),
        UNIT_WIDTH=all(w == num_grid_per_side for _, _, w in shapes),
        **options,
    )


@vision_pos_embed_interp_batch_fwd.register_fake
def _batch_fake(embed_weight, grids, num_grid_per_side, m_size, dtype):
    total = sum(grids[i] * grids[i + 1] * grids[i + 2] for i in range(0, len(grids), 3))
    return embed_weight.new_empty((total, embed_weight.shape[1]), dtype=dtype)


def vision_pos_embed_interp_fwd(embed_weight, t, h, w, num_grid_per_side, m_size, dtype):
    return vision_pos_embed_interp_batch_fwd(embed_weight, [t, h, w], num_grid_per_side, m_size, dtype)
