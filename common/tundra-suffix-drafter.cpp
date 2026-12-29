// Ported from alesha-pro/Tundra v0.1.0 & Niko1221/Strata 0.2.43
// (engine/src/spec/suffix_drafter.cpp)
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and Strata contributors
// Copyright (c) 2026 Alexey Fateev (alesha-pro/Tundra)
// Adapted for OldGen Engine (common_speculative_impl) under MIT.

#include "tundra-suffix-drafter.h"

#include <algorithm>
#include <cstring>

tundra_suffix_drafter::tundra_suffix_drafter(const tundra_suffix_drafter_config & cfg)
    : cfg_(cfg), tab6_(SLOTS_6), tab3_(SLOTS_3) {
    reset();
}

void tundra_suffix_drafter::reset() {
    history_.clear();
    for (auto & b : tab6_) {
        for (size_t w = 0; w < BUCKET_WAYS; ++w) b.pos[w] = EMPTY_POS;
        b.hand = 0;
    }
    for (auto & b : tab3_) {
        for (size_t w = 0; w < BUCKET_WAYS; ++w) b.pos[w] = EMPTY_POS;
        b.hand = 0;
    }
    forward_cursor_   = -1;
    last_match_end_   = -1;
    last_proposed_    = 0;
    rolling_proposed_ = 0;
    rolling_accepted_ = 0;
    silenced_steps_   = 0;
}

uint64_t tundra_suffix_drafter::hash_tokens(const llama_token * toks, int n) noexcept {
    // SplitMix64 / FNV-style fast mixing over n tokens
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t) n;
    for (int i = 0; i < n; ++i) {
        uint64_t x = (uint64_t) (uint32_t) toks[i] + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    }
    return h;
}

void tundra_suffix_drafter::index_position(uint32_t end_pos) noexcept {
    // end_pos is inclusive index of the last token in a 3-gram or 6-gram, where end_pos + 1 exists
    if (end_pos >= 2) {
        const uint64_t h3 = hash_tokens(&history_[end_pos - 2], 3);
        auto & b3 = tab3_[h3 & (SLOTS_3 - 1)];
        b3.pos[b3.hand++ & (BUCKET_WAYS - 1)] = end_pos;
    }
    if (end_pos >= 5) {
        const uint64_t h6 = hash_tokens(&history_[end_pos - 5], 6);
        auto & b6 = tab6_[h6 & (SLOTS_6 - 1)];
        b6.pos[b6.hand++ & (BUCKET_WAYS - 1)] = end_pos;
    }
}

void tundra_suffix_drafter::ingest_all(const std::vector<llama_token> & tokens) {
    reset();
    if (tokens.empty()) return;
    history_.reserve(tokens.size() + 1024);
    for (llama_token t : tokens) {
        history_.push_back(t);
        if (history_.size() >= 4) {
            index_position((uint32_t) history_.size() - 2);
        }
    }
}

void tundra_suffix_drafter::sync_prompt(const std::vector<llama_token> & prompt, llama_token id_last) {
    const size_t target_len = prompt.size() + 1;
    // Detect prefix reuse vs. fresh sequence
    bool prefix_ok = history_.size() <= target_len;
    if (prefix_ok && !history_.empty()) {
        const size_t check_idx = std::min(history_.size() - 1, prompt.size() > 0 ? prompt.size() - 1 : 0);
        if (check_idx < prompt.size() && history_[check_idx] != prompt[check_idx]) {
            prefix_ok = false;
        }
        if (history_[0] != (prompt.empty() ? id_last : prompt[0])) {
            prefix_ok = false;
        }
    }
    if (!prefix_ok) {
        ingest_all(prompt);
        history_.push_back(id_last);
        if (history_.size() >= 4) {
            index_position((uint32_t) history_.size() - 2);
        }
        return;
    }
    for (size_t i = history_.size(); i < prompt.size(); ++i) {
        history_.push_back(prompt[i]);
        if (history_.size() >= 4) {
            index_position((uint32_t) history_.size() - 2);
        }
    }
    if (history_.size() < target_len) {
        history_.push_back(id_last);
        if (history_.size() >= 4) {
            index_position((uint32_t) history_.size() - 2);
        }
    }
}

int32_t tundra_suffix_drafter::best_match(const llama_token * tail, int tail_len, int & out_match_len) const noexcept {
    out_match_len = 0;
    if (tail_len < 3 || history_.size() < 5) return -1;

    const int32_t hist_n = (int32_t) history_.size();
    int32_t best_pos   = -1;
    int32_t best_score = -1;
    int32_t best_mlen  = 0;

    auto eval_candidate = [&](uint32_t cand_end) {
        if (cand_end == EMPTY_POS || (int32_t) cand_end >= hist_n - 2) return;
        // Verify exact suffix match backwards up to 64 tokens
        int mlen = 0;
        const int max_back = std::min({ 64, tail_len, (int) cand_end + 1 });
        while (mlen < max_back && history_[cand_end - mlen] == tail[tail_len - 1 - mlen]) {
            ++mlen;
        }
        if (mlen < 3) return;
        int32_t score = mlen * 4;
        // Strata/Tundra forward-cursor proximity re-lock (+16 equivalents -> +64 scaled bonus)
        if (forward_cursor_ >= 0 &&
            (int32_t) cand_end >= forward_cursor_ &&
            (int32_t) cand_end <= forward_cursor_ + 512) {
            score += 64;
        }
        // Mild recency tie-breaker
        if (score > best_score || (score == best_score && (int32_t) cand_end > best_pos)) {
            best_score = score;
            best_pos   = (int32_t) cand_end;
            best_mlen  = mlen;
        }
    };

    // 1. Direct forward-cursor lock check (O(1) zero-hash fast path when locked onto a copied span)
    if (forward_cursor_ >= 2 && forward_cursor_ < hist_n - 2) {
        eval_candidate((uint32_t) forward_cursor_);
    }

    // 2. 6-gram bucket scan
    if (tail_len >= 6) {
        const uint64_t h6 = hash_tokens(tail + tail_len - 6, 6);
        const auto & b6 = tab6_[h6 & (SLOTS_6 - 1)];
        for (size_t w = 0; w < BUCKET_WAYS; ++w) {
            eval_candidate(b6.pos[w]);
        }
    }

    // 3. 3-gram fallback scan (useful right after a divergence inside a repeated block)
    if (best_mlen < 6) {
        const uint64_t h3 = hash_tokens(tail + tail_len - 3, 3);
        const auto & b3 = tab3_[h3 & (SLOTS_3 - 1)];
        for (size_t w = 0; w < BUCKET_WAYS; ++w) {
            eval_candidate(b3.pos[w]);
        }
    }

    out_match_len = best_mlen;
    return best_pos;
}

bool tundra_suffix_drafter::numeric_progression_draft(
        const llama_token * tail, int tail_len,
        int max_out, std::vector<llama_token> & out) const {
    // Ported from Strata/Tundra fit_column / numeric_progression_draft:
    // Detects periodic records of stride S in [1..16] where all tokens match across 4 consecutive
    // records EXCEPT 1-2 numeric/token-ID columns that follow an exact degree 0..2 finite-difference
    // progression (e.g. "item 1,\nitem 2,\nitem 3,\n" -> "item 4,\n").
    if (tail_len < 8 || max_out <= 0) return false;

    for (int stride = 1; stride <= 16; ++stride) {
        if (tail_len < stride * 4) continue;
        const llama_token * r0 = tail + tail_len - stride * 4;
        const llama_token * r1 = tail + tail_len - stride * 3;
        const llama_token * r2 = tail + tail_len - stride * 2;
        const llama_token * r3 = tail + tail_len - stride * 1;

        int varying_cols = 0;
        bool valid = true;
        llama_token next_rec[16];

        for (int c = 0; c < stride; ++c) {
            const int64_t v0 = r0[c], v1 = r1[c], v2 = r2[c], v3 = r3[c];
            if (v0 == v1 && v1 == v2 && v2 == v3) {
                next_rec[c] = (llama_token) v3;
                continue;
            }
            ++varying_cols;
            if (varying_cols > 2) { valid = false; break; }

            // Finite differences: d1 = first diff, d2 = second diff, d3 = third diff
            const int64_t d1_0 = v1 - v0, d1_1 = v2 - v1, d1_2 = v3 - v2;
            const int64_t d2_0 = d1_1 - d1_0, d2_1 = d1_2 - d1_1;
            const int64_t d3_0 = d2_1 - d2_0;

            // Require exact linear (d2 == 0) or quadratic (d3 == 0 with small step) progression
            int64_t pred = 0;
            if (d2_0 == 0 && d2_1 == 0 && std::abs(d1_2) <= 16) {
                pred = v3 + d1_2; // exact arithmetic progression
            } else if (d3_0 == 0 && std::abs(d2_1) <= 4 && std::abs(d1_2) <= 16) {
                pred = v3 + d1_2 + d2_1; // exact quadratic progression
            } else {
                valid = false;
                break;
            }
            if (pred < 0 || pred > 0x7FFFFFFF) { valid = false; break; }
            next_rec[c] = (llama_token) pred;
        }

        if (valid && varying_cols >= 1) {
            const int n_emit = std::min(max_out, stride);
            out.assign(next_rec, next_rec + n_emit);
            return true;
        }
    }
    return false;
}

std::vector<llama_token> tundra_suffix_drafter::draft(
        const std::vector<llama_token> & prompt, llama_token id_last) {
    sync_prompt(prompt, id_last);
    std::vector<llama_token> out;
    last_proposed_  = 0;
    last_match_end_ = -1;

    if (cfg_.max_draft <= 0 || history_.size() < 6) {
        return out;
    }

    // MoE-safe SilenceTracker gate: if we have >= 16 proposed tokens in the rolling window and
    // acceptance yield is < silence_min_rate (0.25), only emit a 1-token probe every probe_interval steps.
    bool probe_only = false;
    if (rolling_proposed_ >= 16) {
        const float rate = (float) rolling_accepted_ / (float) rolling_proposed_;
        if (rate < cfg_.silence_min_rate) {
            ++silenced_steps_;
            if (silenced_steps_ % std::max(1, cfg_.probe_interval) != 0) {
                return out;
            }
            probe_only = true;
        } else {
            silenced_steps_ = 0;
        }
    }

    int match_len = 0;
    const int32_t mpos = best_match(history_.data(), (int) history_.size(), match_len);

    int max_emit = probe_only ? 1 : cfg_.max_draft;
    if (mpos >= 0 && match_len >= cfg_.min_match_3gram) {
        // Scale draft horizon with match confidence: 3..5-gram -> up to 4 tokens; >=6-gram -> full max_draft
        if (!probe_only && match_len < cfg_.min_match_6gram) {
            max_emit = std::min(max_emit, 4);
        }
        const int32_t avail = (int32_t) history_.size() - 1 - (mpos + 1);
        const int32_t n_copy = std::min<int32_t>(max_emit, std::max<int32_t>(0, avail));
        if (n_copy > 0) {
            out.reserve((size_t) n_copy);
            for (int32_t i = 0; i < n_copy; ++i) {
                out.push_back(history_[(size_t) (mpos + 1 + i)]);
            }
            last_match_end_ = mpos;
            last_proposed_  = (int32_t) out.size();
            return out;
        }
    }

    // Fallback: finite-difference polynomial column progression (lists, enums, numbered tables)
    if (numeric_progression_draft(history_.data(), (int) history_.size(),
                                  std::min(max_emit, 6), out)) {
        last_proposed_ = (int32_t) out.size();
    }

    return out;
}

void tundra_suffix_drafter::accept(uint16_t n_accepted) {
    if (last_proposed_ <= 0) return;

    rolling_proposed_ += (uint32_t) last_proposed_;
    rolling_accepted_ += std::min<uint32_t>(n_accepted, (uint32_t) last_proposed_);
    // Exponential halving decay to keep a ~32-token responsive window
    if (rolling_proposed_ > 64) {
        rolling_proposed_ >>= 1;
        rolling_accepted_ >>= 1;
    }

    if (n_accepted > 0 && last_match_end_ >= 0) {
        forward_cursor_ = last_match_end_ + (int32_t) n_accepted + 1;
        silenced_steps_ = 0;
    } else if (n_accepted == 0) {
        forward_cursor_ = -1;
    }
    last_proposed_ = 0;
}
