// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batched BF16 fixed anchor cache K/V writer for DFlash2 (replaces 32x paged_update_cache per layer).
// Cache shape: [1, num_heads, capacity, head_dim] TILE BF16.
// Input shape: [1, num_heads, block, head_dim]    TILE BF16 (1 <= block <= 32).
// Positions:   [block] ROW_MAJOR int32 (negative entry = skip masked slot).

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t scratch_cb = get_named_compile_time_arg_val("scratch_cb");
    constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
    constexpr uint32_t num_heads = get_named_compile_time_arg_val("num_heads");
    constexpr uint32_t height_tiles = get_named_compile_time_arg_val("height_tiles");
    constexpr uint32_t width_tiles = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");

    constexpr uint32_t tile_height = 32;
    constexpr uint32_t face_height = 16;
    constexpr uint32_t face_bytes = 512;      // 16 * 16 * 2 (BF16)
    constexpr uint32_t face_line_bytes = 32;  // 16 * 2 (BF16)

    const uint32_t core_id = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    if (core_id >= num_heads * width_tiles) {
        return;
    }
    const uint32_t head = core_id / width_tiles;
    const uint32_t width_tile = core_id % width_tiles;

    const uint32_t k_cache_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t v_cache_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t k_new_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t v_new_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_common_arg_val<uint32_t>(4);

    constexpr auto k_cache_args = TensorAccessorArgs<0>();
    constexpr auto v_cache_args = TensorAccessorArgs<k_cache_args.next_compile_time_args_offset()>();
    constexpr auto k_in_args = TensorAccessorArgs<v_cache_args.next_compile_time_args_offset()>();
    constexpr auto v_in_args = TensorAccessorArgs<k_in_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<v_in_args.next_compile_time_args_offset()>();

    const auto k_cache = TensorAccessor(k_cache_args, k_cache_addr);
    const auto v_cache = TensorAccessor(v_cache_args, v_cache_addr);
    const auto k_new = TensorAccessor(k_in_args, k_new_addr);
    const auto v_new = TensorAccessor(v_in_args, v_new_addr);
    const auto positions = TensorAccessor(pos_args, pos_addr);

    // Read all block int32 positions once into local registers.
    cb_reserve_back(scratch_cb, 1);
    const uint32_t scratch = get_write_ptr(scratch_cb);
    noc_async_read_page(0, positions, scratch);
    noc_async_read_barrier();
    int32_t pos[32];
    volatile tt_l1_ptr int32_t* pos_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch);
    for (uint32_t r = 0; r < block; ++r) {
        pos[r] = pos_ptr[r];
    }

    const uint32_t source_tile = head * width_tiles + width_tile;

    auto copy_rows = [&](const auto& src, const auto& dst) {
        noc_async_read_page(source_tile, src, scratch);
        noc_async_read_barrier();
        for (uint32_t source_row = 0; source_row < block; ++source_row) {
            const int32_t dest_row_s = pos[source_row];
            if (dest_row_s < 0) {
                continue;
            }
            const uint32_t dest_row = static_cast<uint32_t>(dest_row_s);
            const uint32_t cache_tile = (head * height_tiles + (dest_row / tile_height)) * width_tiles + width_tile;

            const uint32_t source_face_y = source_row / face_height;
            const uint32_t source_line = source_row % face_height;
            const uint32_t dest_tile_row = dest_row % tile_height;
            const uint32_t dest_face_y = dest_tile_row / face_height;
            const uint32_t dest_line = dest_tile_row % face_height;

            for (uint32_t face_x = 0; face_x < 2; ++face_x) {
                const uint32_t source_offset = (source_face_y * 2 + face_x) * face_bytes + source_line * face_line_bytes;
                const uint32_t dest_offset = (dest_face_y * 2 + face_x) * face_bytes + dest_line * face_line_bytes;
                noc_async_write(scratch + source_offset, dst.get_noc_addr(cache_tile, dest_offset), face_line_bytes);
            }
        }
        noc_async_write_barrier();
    };

    copy_rows(k_new, k_cache);
    copy_rows(v_new, v_cache);

    cb_push_back(scratch_cb, 1);
    cb_pop_front(scratch_cb, 1);
}
