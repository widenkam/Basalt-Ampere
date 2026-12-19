// tests/models/qwen4exp/prefill_auto_cap_test.cpp - single-GPU auto chunk ceiling and cooperative BYIELD chunk grid.
#include "basalt/models/qwen4exp/prefill_auto_cap.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::alone_grid_rows;
    using basalt::models::qwen4exp::auto_chunk_cap;

    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
    constexpr uint64_t kDynamicBlob = 2ull << 20;   // > 1.5 MiB dynamic-quant layer blob
    constexpr uint64_t kSmallBlob = 1380ull << 10;  // < 1.5 MiB uniform 3-bit layer blob

    // Single card with ~89% of experts resident in VRAM: keep 16384 even with a >1.5 MiB dynamic-quant layer.
    check(auto_chunk_cap(1, 1185ull * kGiB / 100, 1333ull * kGiB / 100, kDynamicBlob) == 16384,
          "single GPU at ~89% VRAM residency caps bare auto at 16384");
    check(auto_chunk_cap(1, 80 * kGiB, 100 * kGiB, kDynamicBlob) == 16384,
          "single GPU at exact 80% threshold caps bare auto at 16384");
    check(auto_chunk_cap(1, 14 * kGiB, 13 * kGiB, kDynamicBlob) == 16384,
          "single GPU at 100% VRAM residency caps bare auto at 16384");

    // Heavy RAM-streaming single-GPU regime (<80% resident) and multi-GPU modes keep 65536 when blobs exceed 1.5 MiB.
    check(auto_chunk_cap(1, 20 * kGiB, 120 * kGiB, kDynamicBlob) == 65536,
          "single GPU streaming large pack (<80% VRAM) keeps 65536 auto ceiling");
    check(auto_chunk_cap(2, 12 * kGiB, 13 * kGiB, kDynamicBlob) == 65536,
          "multi-GPU mode keeps 65536 auto ceiling for large blobs");
    check(auto_chunk_cap(1, 10 * kGiB, 100 * kGiB, kSmallBlob) == 16384,
          "small expert blobs keep 16384 ceiling");

    // Cooperative BYIELD grid for multi-slot qwen4exp admissions.
    check(alone_grid_rows(0, false, 16384) == 0, "single-slot / split / turns mode keeps ungridded solo read");
    check(alone_grid_rows(8192, true, 16384) == 0, "unshared draft cells keep ungridded solo read");
    check(alone_grid_rows(8192, false, 16384) == 16384, "multi-slot 16K read_cap aligns alone_grid_rows to 16384");
    check(alone_grid_rows(8192, false, 65536) == 16384, "multi-slot wider read_cap bounds BYIELD latency at 16384");
    check(alone_grid_rows(8192, false, 8192) == 8192, "multi-slot 8K read_cap uses 8192 grid");
    check(alone_grid_rows(8192, false, 12288) == 8192, "multi-slot 12K read_cap rounds down to canonical 8192 multiple");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
