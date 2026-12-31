#pragma once
#include <cstdint>

namespace basalt::dense::fitq2_moe {

/// 16-byte header at offset 0 of every per-expert FITQ 2.0 gated blob (offsets relative to blob + 16).
struct Fitq2GatedHeader {
    uint32_t up_off;
    uint32_t down_off;
    uint32_t tail_off;
    uint16_t gu_type;
    uint16_t d_type;
};
static_assert(sizeof(Fitq2GatedHeader) == 16);

void ensure_scratch(int64_t cap_entries, int64_t E, int64_t F, int64_t max_experts = 256);

void decode_grouped(
    int64_t E, int64_t F,
    const unsigned long long* grp_ptr,
    const int32_t* grp_start,
    const int32_t* n_groups,
    const int32_t* ent_dst,
    const int32_t* ent_tok,
    int64_t cap_groups, int64_t pairs,
    const float* x, float* y,
    void* stream);

void prompt_grouped(
    int64_t E, int64_t F,
    const unsigned long long* expert_blobs, int n_experts,
    const int32_t* bounds, const int32_t* ent_tok, const int32_t* ent_dst,
    int64_t pairs, const float* x, float* y,
    void* stream);

}  // namespace basalt::dense::fitq2_moe
