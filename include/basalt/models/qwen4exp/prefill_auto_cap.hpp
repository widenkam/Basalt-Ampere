// include/basalt/models/qwen4exp/prefill_auto_cap.hpp - read-time chunk ceiling for bare --prefill auto.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp {

/// Maximum chunk size `--prefill auto` chooses when no explicit chunk ceiling is given.
/// On a single card whose expert cache already holds at least 80% of the model's expert bytes, borrowing a wider
/// chunk evicts more resident VRAM experts than it saves re-streaming uncached RAM experts.
inline constexpr int64_t auto_chunk_cap(size_t n_cards, uint64_t cache_fill_bytes, uint64_t expert_total_bytes,
                                        uint64_t max_blob) noexcept {
    const bool high_vram_share = expert_total_bytes == 0 || cache_fill_bytes >= expert_total_bytes ||
                                 (cache_fill_bytes <= (~uint64_t{0} / 5) &&
                                  expert_total_bytes <= (~uint64_t{0} / 4) &&
                                  5 * cache_fill_bytes >= 4 * expert_total_bytes);
    if (n_cards <= 1 && high_vram_share) return 16384;
    return max_blob > (3u << 19) ? 65536 : 16384;
}

/// Canonical chunk grid for an idle multi-slot admission (`prefill_alone_rows`), aligned to `between_rows` so the
/// read can yield cleanly (`BYIELD`) at chunk boundaries without streaming RAM experts more often than 16K chunks.
inline constexpr int alone_grid_rows(int window_rows, bool shared_draft_only, int64_t read_cap,
                                     int between_rows = 8192) noexcept {
    if (window_rows <= 0 || shared_draft_only || between_rows <= 0) return 0;
    const int64_t cap = read_cap > between_rows ? read_cap : between_rows;
    const int64_t aligned = (cap / between_rows) * between_rows;
    return (int) (aligned > 16384 ? 16384 : aligned);
}

}  // namespace basalt::models::qwen4exp
