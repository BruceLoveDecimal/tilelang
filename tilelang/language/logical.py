"""Logical operations exposed on the TileLang language surface."""

from __future__ import annotations

from tilelang import language as T
from tvm.tirx import Buffer, BufferRegion, BufferLoad
from tvm import tirx
from tilelang.utils.language import get_buffer_elems, is_fragment, is_shared, to_tile_region
from tilelang._typing import BufferLikeType


def _emit_logical_query(op_name: str, buffer: BufferLikeType) -> tirx.PrimExpr:
    return_type: str = "bool"
    if not isinstance(buffer, (Buffer, BufferRegion)):
        raise ValueError(f"Invalid buffer type: {type(buffer)}")
    if is_shared(buffer) or is_fragment(buffer):
        return T.call_intrin(
            return_type,
            tirx.op.Op.get(op_name),
            to_tile_region(buffer, access_type="r"),
        )
    if isinstance(buffer, Buffer):
        elems = get_buffer_elems(buffer)
        return T.call_intrin(return_type, tirx.op.Op.get(op_name), T.access_ptr(buffer, "r"), elems)
    buf, region = buffer.buffer, buffer.region
    new_region = []
    extent = 1
    for i, r in enumerate(region):
        extent = r.extent
        if extent == 1:
            new_region.append(r.min)
        else:
            # check the idx is the last dimension
            if i != len(region) - 1:
                raise ValueError(
                    "Only support the last dimension to be for T.any currently, please contact us if you need this feature"
                )
            new_region.append(r.min)
    buffer_load = BufferLoad(buf, new_region)
    return T.call_intrin(
        return_type,
        tirx.op.Op.get(op_name),
        T.access_ptr(buffer_load, "r", extent=extent),
        extent,
    )


def any_of(buffer: BufferLikeType) -> tirx.PrimExpr:
    """Check if any element in the buffer is true.

    Args:
        buffer: Either a TVM buffer or buffer region to be checked

    Returns:
        A TVM intrinsic call that performs the any operation
    """
    return _emit_logical_query("tl.any_of", buffer)


def all_of(buffer: BufferLikeType) -> tirx.PrimExpr:
    """Check if all elements in the buffer are true.

    Args:
        buffer: Either a TVM buffer or buffer region to be checked

    Returns:
        A TVM intrinsic call that performs the all operation
    """
    return _emit_logical_query("tl.all_of", buffer)
