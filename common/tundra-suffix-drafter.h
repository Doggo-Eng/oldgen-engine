// Ported from alesha-pro/Tundra v0.1.0 & Niko1221/Strata 0.2.43
// (engine/include/strata/spec/suffix_drafter.hpp & engine/src/spec/suffix_drafter.cpp)
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and Strata contributors
// Copyright (c) 2026 Alexey Fateev (alesha-pro/Tundra)
// Adapted for OldGen Engine (common_speculative_impl) under MIT.

#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct tundra_suffix_drafter_config {
    int32_t max_draft        = 12;
    int32_t min_match_3gram  = 3;
    int32_t min_match_6gram  = 6;
    float   silence_min_rate = 0.25f; // MoE-safe: silence below 25% acceptance yield
    int32_t probe_interval   = 12;    // 1-token re-probe every N silenced steps
};

class tundra_suffix_drafter {
public:
    explicit tundra_suffix_drafter(const tundra_suffix_drafter_config & cfg = {});

    void reset();
    void ingest_all(const std::vector<llama_token> & tokens);
    void sync_prompt(const std::vector<llama_token> & prompt, llama_token id_last);

    // Propose up to max_draft continuation tokens (0 VRAM, O(1) 8-way hash + polynomial progression).
    std::vector<llama_token> draft(const std::vector<llama_token> & prompt, llama_token id_last);

    // Online acceptance feedback for SilenceTracker + cursor advance.
    void accept(uint16_t n_accepted);

private:
    static constexpr size_t   BUCKET_WAYS = 8;
    static constexpr size_t   SLOTS_6     = 1u << 15; // 32K buckets x 8 ways = 256K positions
    static constexpr size_t   SLOTS_3     = 1u << 14; // 16K buckets x 8 ways = 128K positions
    static constexpr uint32_t EMPTY_POS   = 0xFFFFFFFFu;

    struct bucket8 {
        uint32_t pos[BUCKET_WAYS];
        uint8_t  hand = 0;
    };

    tundra_suffix_drafter_config cfg_;
    std::vector<llama_token>     history_;
    std::vector<bucket8>         tab6_;
    std::vector<bucket8>         tab3_;

    int32_t  forward_cursor_   = -1;
    int32_t  last_match_end_   = -1;
    int32_t  last_proposed_    = 0;

    // Rolling 32-step SilenceTracker (ported from Strata/Tundra SilenceTracker)
    uint32_t rolling_proposed_ = 0;
    uint32_t rolling_accepted_ = 0;
    int32_t  silenced_steps_   = 0;

    static uint64_t hash_tokens(const llama_token * toks, int n) noexcept;
    void            index_position(uint32_t end_pos) noexcept;
    int32_t         best_match(const llama_token * tail, int tail_len, int & out_match_len) const noexcept;
    bool            numeric_progression_draft(const llama_token * tail, int tail_len,
                                              int max_out, std::vector<llama_token> & out) const;
};
