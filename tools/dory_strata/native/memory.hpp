#pragma once

// Startup-only allocation plans for the pinned Dory layout. The allocator and
// fit check share these counts; no model settings are changed to make them fit.
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace dory::memory {
constexpr int width=3072, vocabulary=131072, batch=512;
constexpr int first_recurrent=14, last_recurrent=38, blocks=52, max_drafts=16;
constexpr int max_parallel=64;
constexpr int delta=64*width, recurrent=delta+3*11264;
constexpr int row_bytes=width/32*34, kv_row_bytes=2176;
constexpr std::size_t mib=1024*1024, scratch_bytes=96*mib;
constexpr std::size_t embedding_bytes=std::size_t(vocabulary)*row_bytes;
constexpr std::size_t optional_reserve_bytes=2048*mib;
inline bool fits_optional_embedding(std::size_t free_bytes,std::size_t control_bytes) {
    return free_bytes>=optional_reserve_bytes+embedding_bytes+control_bytes;
}
constexpr std::size_t arena_bytes=std::size_t(batch)*65536*sizeof(float);
constexpr char layers[]="M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
static_assert(sizeof(layers)==blocks+1 && sizeof(float)==4);

inline bool supported(int major,int minor,int warp,int threads,std::size_t shared) {
    return (major>7 || (major==7 && minor>=5)) && warp==32 && threads>=512 && shared>=40320;
}

inline bool int8_tensor_cores(int major,int minor) {
    // NVIDIA CUDA Programming Guide, compute-capabilities Table 36. Newer
    // does not always imply INT8 MMA (10.7 omits it). Unknown families retain
    // the DP4A path rather than making an unsupported instruction assumption.
    // https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
    switch(major*10+minor) {
        case 80: case 86: case 87: case 89: case 90:
        case 100: case 103: case 110: return true;
        default: return major==12; // Table 36 specifies the whole 12.x family.
    }
}

enum class Part { shared, target, draft };
struct PathPlan {
    int caches=0;
    std::size_t cache_bytes=0, state=0, history=0, constants=0, logits=0;
    std::size_t total() const { return caches*cache_bytes+state+history+constants+logits; }
};

inline void validate(int loops,int capacity,int drafts) {
    if(loops<1 || loops>4 || capacity<1 || capacity>262144 || drafts<0 || drafts>max_drafts)
        throw std::invalid_argument("Invalid Dory memory configuration");
}

inline PathPlan path(Part part,int loops,int capacity,int drafts,int parallel=0,bool lookup=false) {
    validate(loops,capacity,drafts);
    PathPlan plan;
    if(part==Part::draft && (!drafts || lookup)) return plan;
    const bool front=part==Part::shared;
    const int passes=part==Part::target?loops:1;
    int states=0;
    for(int i=front?0:first_recurrent;i<(front?first_recurrent:blocks);++i) {
        const int copies=i>=first_recurrent && i<last_recurrent?passes:1;
        if(layers[i]=='M') states+=copies;
        if(layers[i]=='*') plan.caches+=copies;
    }
    plan.cache_bytes=std::size_t(capacity)*kv_row_bytes;
    plan.state=std::size_t(states)*recurrent*sizeof(float);
    // Parallel verification advances the draft only after acceptance. It needs
    // no draft rollback history beyond the unchanged fixed path's allocation.
    const int saves=part==Part::draft?drafts-1:drafts;
    plan.history=std::size_t(saves)*plan.state;
    if(!front) {
        plan.constants=std::size_t((24*passes+14)*(3*width+256)+4*width*passes)*sizeof(float);
        plan.logits=std::size_t(part==Part::target?drafts+1:1)*vocabulary*sizeof(float);
    }
    return plan;
}

inline std::size_t runtime(int loops,int capacity,int drafts,int parallel=0,bool lookup=false) {
    validate(loops,capacity,drafts);
    if(lookup && (drafts<1 || drafts>4 || parallel))
        throw std::invalid_argument("Invalid Dory lookup configuration");
    if(parallel && (parallel!=16 && parallel!=32 && parallel!=64))
        throw std::invalid_argument("Invalid parallel Dory window");
    if(parallel && (loops<=1 || !drafts))
        throw std::invalid_argument("Parallel Dory requires a target and draft path");
    drafts=(lookup || loops>1)?drafts:0;
    std::size_t bytes=std::size_t(batch)*row_bytes+sizeof(int)+scratch_bytes+arena_bytes;
    bytes+=path(Part::shared,loops,capacity,drafts,parallel,lookup).total();
    bytes+=path(Part::target,loops,capacity,drafts,parallel,lookup).total();
    if(drafts && !lookup) bytes+=path(Part::draft,loops,capacity,drafts,parallel).total()+std::size_t(drafts+2)*width*sizeof(float);
    // Only two baseline recurrent snapshots, never a rollback copy per guess.
    if(parallel) bytes+=path(Part::shared,loops,capacity,drafts).state+
        path(Part::draft,loops,capacity,drafts).state+
        std::size_t(parallel)*(vocabulary*sizeof(float)+sizeof(int));
    return bytes;
}

// Fusion finishes before runtime buffers are allocated, and releases each old
// group as its replacement is installed. These peaks are not simultaneous.
inline std::size_t required_after_upload(int loops,int capacity,int drafts,int parallel=0,bool lookup=false) {
    constexpr std::size_t largest_fused=std::size_t(row_bytes)*14720;
    return std::max(largest_fused,runtime(loops,capacity,drafts,parallel,lookup));
}

constexpr int max_lanes=4, max_lookahead=128;
constexpr std::size_t lane_reserve_bytes=512*mib;
// Branch attention preserves the single-token reduction order. Wider query
// batches therefore need more partials, not a different numerical kernel.
constexpr std::size_t lane_scratch_bytes(int lookahead) {
    return std::max(scratch_bytes,std::size_t(lookahead+1)*128*132*24*sizeof(float));
}
constexpr bool lane_rows_fit(int lanes,int lookahead) {
    return std::size_t(lanes)*(lookahead+1)<=batch;
}
inline void validate_lanes(int loops,int capacity,int lanes,int lookahead) {
    validate(loops,capacity,0);
    if(lanes<2 || lanes>max_lanes || lookahead<1 || lookahead>max_lookahead)
        throw std::invalid_argument("Invalid Q4 Dory lanes or lookahead");
}
inline std::size_t lane_runtime(int loops,int capacity,int lanes,int lookahead) {
    validate_lanes(loops,capacity,lanes,lookahead);
    // Main paths retain one accepted history each, without speculative snapshots.
    std::size_t bytes=runtime(loops,capacity,0)+lane_scratch_bytes(lookahead)-scratch_bytes;
    for(Part part:{Part::shared,Part::target}) {
        const auto p=path(part,loops,capacity,0);
        bytes+=std::size_t(lanes)*(lookahead+1)*p.state;
        bytes+=std::size_t(p.caches)*lanes*(lookahead+1)*kv_row_bytes;
    }
    bytes+=std::size_t(lanes)*(lookahead+1)*(vocabulary*sizeof(float)+sizeof(int));
    // Projection compaction reuses one buffer, never a second weight bank or
    // vocabulary-sized temporary. Storage remains stable for graph replay.
    bytes+=std::size_t(lanes)*(lookahead+1)*((12288+width+14720)*sizeof(float)+2*sizeof(int));
    return bytes;
}

inline int fit_lane_lookahead(int loops,int capacity,int lanes,int requested,std::size_t free_bytes) {
    validate_lanes(loops,capacity,lanes,requested);
    const auto fits=[&](int count,std::size_t reserve) {
        if(!lane_rows_fit(lanes,count)) return false;
        const auto needed=lane_runtime(loops,capacity,lanes,count);
        return free_bytes>=needed && free_bytes-needed>=reserve;
    };
    // Preserve the established allocation at every setting through sixteen.
    if(requested<=16) return fits(requested,0)?requested:0;
    if(fits(requested,lane_reserve_bytes)) return requested;
    for(int count:{96,64,48,32,24,16})
        if(count<requested && fits(count,lane_reserve_bytes)) return count;
    // A wide request may still use the working sixteen-token baseline when
    // mandatory buffers fit but additional startup headroom is unavailable.
    return fits(16,0)?16:0;
}

} // namespace dory::memory
