#pragma once
// --block-cache for the `strata` engine's serve loop (generate.cpp: the Qwen3.8-Flash-Next geometry and the others it is
// built for, Qwen4 with q4_lite among them): PolyCache's tree of 128-token blocks in place of parking whole
// conversations.  What a sequence leaves splits as the conversation cache says: the POSITIONAL state (each QSA layer's
// K/V and indexer pooled rows, the draft layer's K/V) is what a block holds - kGrain / page cells of each layer, byte
// ranges of the identity layout (conversation_kv_range_save / _load); the RUNNING state (GDN recurrences and conv
// histories, the indexer tails, the PLE history) is a conversation checkpoint.
//
// Where a request's prompt is read from is block_way::choose()'s decision (include/strata/program/block_way.hpp): an
// exact state (the live session, the serve loop's deepest checkpoint, an idle --batch slot, an anchor - a checkpoint kept
// at the end of an earlier answer with the pages of its part block) or, when it reads more than K + 128 tokens fewer,
// a replay (the blocks below s from the cache, the running state at s rebuilt from empty, the K tokens [s, r) read
// again).  For an anchor or a replay the positional cells below the resume point are loaded here - above the live
// session's whole blocks when there is a live session - and the resume point goes into the serve loop's checkpoint
// chain (`checks`) as a checkpoint, which the loop then restores and reads on from, as for any of its own.  After the
// answer the whole blocks the cache does not have go to it, and the end becomes an anchor.
//
// approx_from_ is where the rows of the serve loop's current history (the live session and its chain) start to come
// from a rebuilt state (-1: none); every block put from or past it carries kFromReplay.  It changes only with the way a
// request takes, in resume(), and on a failure or a flush.
#include "block_cache.hpp"   // third_party/polycache/src, on the strata target's include path
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/session.hpp"
#include "strata/program/block_way.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace strata::program {

class BlockTrack {
public:
    static constexpr int64_t kGrain = 128;

    struct Report {
        // block_way's name of the way taken (live, checkpoint, slot, anchor, replay, fresh), or why the request did not
        // ask the cache (skip-pictures, skip-mode, skip-flush); "slot" too for a --batch slot's commit (commit_from)
        const char* way = "fresh";
        int64_t n = 0, at = 0, s = 0, r = 0, blocks = 0, from_disk = 0;
        double match_ms = 0, load_ms = 0, put_ms = 0, anchor_ms = 0;
        size_t put = 0, put_replay = 0;
        size_t prefetch_asked = 0;  // the max_blocks of the prefetch commit() asked for (0: none)
    };

    BlockTrack(std::unique_ptr<kvc::KvCacheProvider> cache, int64_t replay, int anchors, FILE* log)
        : cache_(std::move(cache)), k_(replay), max_anchors_((size_t) std::max(anchors, 0)), log_(log) {}

    /// The engine's states: the main session and the draft layer (null: none).  Their geometry is fixed for the run.
    bool bind(core::SessionState* ss, const core::ModelGeometry* g, const core::QsaState* draft, std::string& key,
              std::string& why) {
        ss_ = ss, g_ = g, draft_ = draft;
        const int64_t pages = kGrain / page();
        block_bytes_ = 0;
        for (size_t j = 0; j < layers(); ++j) block_bytes_ += core::conversation_kv_range_bytes(layer(j), *g_, pages, true);
        if (draft_) block_bytes_ += core::conversation_kv_range_bytes(*draft_, *g_, pages, false);
        if (block_bytes_ == 0 || block_bytes_ % kGrain) { why = "the K/V of a block is no whole number of bytes a token"; return false; }
        key += " row_bytes=" + std::to_string(block_bytes_ / kGrain) + " draft=" + (draft_ ? "1" : "0");
        return cache_->describe({key, block_bytes_ / kGrain, (uint32_t) kGrain}, why);
    }
    size_t row_bytes() const { return block_bytes_ / kGrain; }
    /// --block-prefetch-tokens: after each commit, up to `n` blocks below the sequence's last whole block (its
    /// continuation used most recently) go to RAM on the cache's own thread.  0 (the default): none asked.
    void set_prefetch_blocks(size_t n) { prefetch_blocks_ = n; }

    /// Every request starts here: its report line (say()) describes this request only.  n: the prompt's tokens.
    void begin(int64_t n) {
        rep_ = Report{};
        rep_.n = n;
    }
    /// The request does not ask the cache (`why`: skip-pictures, skip-mode, skip-flush); the serve loop picks on its own.
    void skip(const char* why) { rep_.way = why; }

    /// #879: non-finite logits dropped every state that may hold the poison.  The anchors go with them and the rows
    /// from a rebuilt state are forgotten; the caller does not ask the cache for the request that sees the flush (it
    /// reads its prompt from token 0).  Blocks already in the cache stay: a request that met non-finite logits commits
    /// nothing (its live session is invalid), so every block came from a request whose logits stayed finite.
    void flush() {
        anchors_.clear();
        approx_from_ = -1;
    }

    /// What the serve loop holds besides the live session, for the prompt of this request: the deepest checkpoint of its
    /// chain the prompt starts with, and the longest start of the prompt an idle --batch slot holds (with where that
    /// slot's rows from a rebuilt state start, -1: none).  -1: none.
    struct Held {
        int64_t checkpoint = -1;
        int64_t slot = -1, slot_approx = -1;
    };

    /// Before the serve loop picks where a request goes on from (after begin()).  live: what the session holds
    /// (live_ok: valid).  The way is block_way::choose()'s: an exact state (live, checkpoint, slot, anchor) unless a
    /// replay reads more than K + 128 tokens fewer.  For an anchor or a replay the cells below the resume point are loaded
    /// (only the blocks above what the live session holds, when there is one) and the checkpoint to put into the loop's
    /// chain is returned (ids = the prompt's first `at` tokens); the caller then drops the live session and its chain.
    /// false: the loop goes on from live, its checkpoint or the slot, or reads from 0.  On an error the session is in an
    /// unknown state: the caller drops live and reads from 0.
    bool resume(const std::vector<int32_t>& ids, const std::vector<int32_t>& live, bool live_ok, const Held& held,
                core::ConversationCheckpoint& out, std::string& error) {
        const int64_t n = (int64_t) ids.size(), cap = std::max<int64_t>(0, n - 1);
        rep_.n = n;
        block_way::Inputs in;
        in.n = n;
        in.grain = kGrain;
        in.replay = k_;
        in.live = live_ok && live.size() <= ids.size() && std::equal(live.begin(), live.end(), ids.begin()) ?
                  (int64_t) live.size() : -1;
        in.checkpoint = held.checkpoint;
        in.slot = held.slot;
        const auto t0 = Clock::now();   // (chain and match read metadata only: no rows move before a way is picked)
        const std::vector<kvc::BlockId> chain = cache_->chain(ids.data(), (size_t) n);
        in.blocks = (int64_t) cache_->match(ids.data(), (size_t) n);
        rep_.match_ms = ms_since(t0);
        // the furthest anchor the prompt starts with whose blocks below are cached
        Anchor* best = nullptr;
        for (Anchor& a : anchors_) {
            const int64_t at = (int64_t) a.ck.ids.size();
            if (at > cap || at / kGrain > in.blocks || !std::equal(a.ck.ids.begin(), a.ck.ids.end(), ids.begin())) continue;
            if (!best || at > (int64_t) best->ck.ids.size()) best = &a;
        }
        in.anchor = best ? (int64_t) best->ck.ids.size() : -1;
        const block_way::Choice c = block_way::choose(in);
        rep_.way = block_way::name(c.way);
        rep_.at = c.at;
        switch (c.way) {
        case block_way::Way::Live:
            return false;   // (the live session's rows from a rebuilt state stay where they start)
        case block_way::Way::Checkpoint:
            // the checkpoint is a state of the live session's own history: from a rebuilt state when it lies at or past
            // where those rows start
            if (approx_from_ > c.at) approx_from_ = -1;
            return false;
        case block_way::Way::Slot:
            approx_from_ = held.slot_approx;
            return false;
        case block_way::Way::Fresh:
            approx_from_ = -1;
            return false;
        case block_way::Way::Anchor:
        case block_way::Way::Replay:
            break;
        }
        // the live session's whole blocks already hold the prompt's rows below them: only the blocks above are loaded
        const int64_t from = in.live > 0 ? in.live / kGrain : 0;
        const auto t1 = Clock::now();
        if (c.way == block_way::Way::Anchor) {
            const int64_t at = c.at, j = at / kGrain;
            if (!load_blocks(chain, from, j, error)) return fail();
            if (!load_part(j * kGrain, best->part, error)) return fail();
            if (!refresh(at, error)) return fail();
            core::conversation_checkpoint_join(best->ck.gdn.data());   // (STRATA_CKPT_ASYNC: its GDN bytes landed)
            out = best->ck;   // a copy: the anchor stays for the next request that comes back to it
            out.dev_tag = 0;  // (no VRAM copy of its state goes with the copy)
            best->used = ++clock_;
            approx_from_ = best->approx;
            rep_.blocks = j - std::min(from, j);
        } else {
            if (!load_blocks(chain, from, c.s / kGrain, error)) return fail();
            if (!refresh(c.s, error)) return fail();
            if (!zero_checkpoint(out, ids, c.s, error)) return fail();
            approx_from_ = c.s;   // the rows from s on come from a rebuilt state
            rep_.s = c.s, rep_.r = c.r, rep_.blocks = c.s / kGrain - std::min(from, c.s / kGrain);
        }
        rep_.load_ms = ms_since(t1);
        return true;
    }

    /// After an answer: `live` is what the session holds (prompt and answer, the state at its end).  The whole blocks
    /// the cache lacks go to it; the end becomes an anchor.  The device is idle.
    void commit(const std::vector<int32_t>& live) {
        const auto t0 = Clock::now();
        const int64_t whole = (int64_t) live.size() / kGrain;
        std::string error;
        if (whole > 0) {
            const std::vector<kvc::BlockId> chain = cache_->chain(live.data(), (size_t) (whole * kGrain));
            for (int64_t j = 0; j < whole; ++j) {
                if (cache_->has(chain[(size_t) j])) continue;
                auto rows = kvc::make_rows(block_bytes_);
                if (!save_pages(j * kGrain / page(), kGrain / page(), rows->data(), error)) {
                    std::fprintf(log_, "strata serve: block cache: a block's copy failed: %s\n", error.c_str());
                    break;
                }
                const bool approx = approx_from_ >= 0 && (j + 1) * kGrain > approx_from_;
                cache_->put(chain[(size_t) j], j ? chain[(size_t) j - 1] : kvc::BlockId{}, (uint32_t) j,
                            approx ? kvc::kFromReplay : 0, std::move(rows));
                ++rep_.put;
                rep_.put_replay += approx ? 1 : 0;
            }
            if (prefetch_blocks_ > 0) {   // (it returns at once: the walk runs on the cache's thread, after its fetches)
                cache_->prefetch(chain.back(), prefetch_blocks_);
                rep_.prefetch_asked = prefetch_blocks_;
            }
        }
        rep_.put_ms = ms_since(t0);
        const auto t1 = Clock::now();
        if (max_anchors_ > 0 && !live.empty()) {
            Anchor a;
            a.ck.ids = live;
            a.approx = approx_from_;
            a.used = ++clock_;
            const int64_t at = (int64_t) live.size(), j = at / kGrain;
            const int64_t pages = (at - j * kGrain + page() - 1) / page();
            a.part.resize((size_t) pages * page_bytes());
            if (core::conversation_checkpoint_save(a.ck, *ss_, *g_, error) &&
                (pages == 0 || save_pages(j * kGrain / page(), pages, a.part.data(), error))) {
                // one anchor per place: an older one for the same tokens goes
                anchors_.erase(std::remove_if(anchors_.begin(), anchors_.end(),
                                              [&](const Anchor& x) { return x.ck.ids == live; }), anchors_.end());
                anchors_.push_back(std::move(a));
                while (anchors_.size() > max_anchors_) {
                    auto old = std::min_element(anchors_.begin(), anchors_.end(),
                                                [](const Anchor& x, const Anchor& y) { return x.used < y.used; });
                    anchors_.erase(old);
                }
            } else {
                std::fprintf(log_, "strata serve: block cache: the anchor at the end was not kept: %s\n", error.c_str());
            }
        }
        rep_.anchor_ms = ms_since(t1);
    }

    /// --batch: what a slot's session holds (`ids`: the tokens it has read, the state at their end), before another
    /// conversation overwrites it - its whole blocks the cache lacks (the answer's, decoded in the slot) and an anchor
    /// at its end.  `approx`: where its rows from a rebuilt state start (-1: none).  The main session's own state is
    /// left as it was.  Not with a draft layer: the slot's draft K/V is not the one bound here.
    void commit_from(core::SessionState& slot, const std::vector<int32_t>& ids, int64_t approx) {
        if (draft_ || ids.empty()) return;
        core::SessionState* main = ss_;
        const int64_t main_approx = approx_from_;
        const Report main_rep = rep_;
        ss_ = &slot;
        approx_from_ = approx;
        rep_ = Report{};
        rep_.way = "slot";
        rep_.n = (int64_t) ids.size();
        commit(ids);
        say_line(0);
        ss_ = main;
        approx_from_ = main_approx;
        rep_ = main_rep;
    }
    /// where the main session's rows from a rebuilt state start (-1: none), for the slot it is copied to
    int64_t approx() const { return approx_from_; }

    /// The serve loop's history is dropped and the prompt is read from token 0 (resume() failed, or a mode switch): no
    /// rows of the new history come from a rebuilt state.
    void drop() { approx_from_ = -1; }

    void say(double prompt_ms) const { say_line(prompt_ms); }
    void say_line(double prompt_ms) const {
        if (!log_) return;
        const kvc::ProviderStats st = cache_->stats();
        size_t anchor_bytes = 0;
        for (const Anchor& a : anchors_) anchor_bytes += a.ck.bytes() + a.part.size();
        char pf[128] = "";   // with --block-prefetch-tokens only
        if (prefetch_blocks_ > 0)
            std::snprintf(pf, sizeof pf, " | prefetch %zu blocks asked, %llu brought from disk so far, %llu walks pending",
                          rep_.prefetch_asked, (unsigned long long) st.prefetched, (unsigned long long) st.prefetch_queued);
        std::fprintf(log_, "strata serve: block cache: way=%s n=%lld at=%lld s=%lld r=%lld blocks=%lld | match %.2f ms, load "
                           "%.1f ms, prompt %.0f ms | put %zu blocks (%zu after a replay) in %.1f ms, anchor %.1f ms | "
                           "tree %llu nodes, %llu in RAM (%.0f MiB), %llu on disk (%.0f MiB), %llu after a replay | "
                           "anchors %zu (%.0f MiB)%s\n",
                     rep_.way, (long long) rep_.n, (long long) rep_.at, (long long) rep_.s, (long long) rep_.r,
                     (long long) rep_.blocks, rep_.match_ms, rep_.load_ms, prompt_ms, rep_.put, rep_.put_replay,
                     rep_.put_ms, rep_.anchor_ms, (unsigned long long) st.nodes, (unsigned long long) st.ram_nodes,
                     st.ram_bytes / 1048576.0, (unsigned long long) st.disk_nodes, st.disk_bytes / 1048576.0,
                     (unsigned long long) st.from_replay, anchors_.size(), anchor_bytes / 1048576.0, pf);
        std::fflush(log_);
    }
    const Report& report() const { return rep_; }

private:
    using Clock = std::chrono::steady_clock;
    struct Anchor {
        core::ConversationCheckpoint ck;   ///< the running state; ck.ids are its tokens
        std::vector<uint8_t> part;         ///< the pages of its part block, [128 * (at / 128), at) rounded up to a page
        int64_t approx = -1;
        uint64_t used = 0;
    };
    static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
    bool fail() { approx_from_ = -1; return false; }

    int64_t page() const { return strata::kernels::qsa_real_shapes().page_size; }
    size_t layers() const { return (size_t) std::max<int64_t>(ss_->qsa_alloc, 0); }
    const core::QsaState& layer(size_t j) const { return ss_->qsa_states[(size_t) ss_->qsa_ord0 + j]; }
    size_t page_bytes() const { return block_bytes_ / (size_t) (kGrain / page()); }

    /// pages [first, first + count) of every layer, back to back: each layer's run, then the draft's
    bool save_pages(int64_t first, int64_t count, uint8_t* dst, std::string& error) {
        if (cudaDeviceSynchronize() != cudaSuccess) { error = "device synchronize"; return false; }
        size_t at = 0;
        for (size_t j = 0; j < layers(); ++j) {
            if (!core::conversation_kv_range_save(layer(j), *g_, first, count, true, dst + at, error)) return false;
            at += core::conversation_kv_range_bytes(layer(j), *g_, count, true);
        }
        if (draft_) {
            if (!core::conversation_kv_range_save(*draft_, *g_, first, count, false, dst + at, error)) return false;
        }
        return true;
    }
    bool load_pages(int64_t first, int64_t count, const uint8_t* src, std::string& error) {
        size_t at = 0;
        for (size_t j = 0; j < layers(); ++j) {
            if (!core::conversation_kv_range_load(layer(j), *g_, first, count, true, src + at, error)) return false;
            at += core::conversation_kv_range_bytes(layer(j), *g_, count, true);
        }
        if (draft_ && !core::conversation_kv_range_load(*draft_, *g_, first, count, false, src + at, error)) return false;
        return true;
    }
    /// blocks [from, j) from the cache into the cells
    bool load_blocks(const std::vector<kvc::BlockId>& chain, int64_t from, int64_t j, std::string& error) {
        if (j <= from) return true;
        if (cudaDeviceSynchronize() != cudaSuccess) { error = "device synchronize"; return false; }
        const std::vector<kvc::BlockId> want(chain.begin() + from, chain.begin() + j);
        const uint64_t disk0 = cache_->stats().fetch_disk;
        const std::shared_ptr<kvc::Fetch> f = cache_->fetch(want);
        for (int64_t i = from; i < j; ++i) {
            kvc::Rows rows = f->wait((size_t) (i - from));
            if (!rows) { error = "a block left the cache"; return false; }
            if (!load_pages(i * kGrain / page(), kGrain / page(), rows->data(), error)) return false;
        }
        rep_.from_disk = (int64_t) (cache_->stats().fetch_disk - disk0);
        return true;
    }
    /// an anchor's part block: its pages, rearranged from save_pages' order (layer runs of `pages` pages)
    bool load_part(int64_t first_cell, const std::vector<uint8_t>& part, std::string& error) {
        if (part.empty()) return true;
        const int64_t pages = (int64_t) (part.size() / page_bytes());
        return load_pages(first_cell / page(), pages, part.data(), error);
    }
    bool refresh(int64_t upto, std::string& error) {
        for (size_t j = 0; j < layers(); ++j)
            if (!core::conversation_kv_refresh(layer(j), *g_, upto, error)) return false;
        if (draft_ && !core::conversation_kv_refresh(*draft_, *g_, upto, error)) return false;
        return cudaDeviceSynchronize() == cudaSuccess || (error = "device synchronize", false);
    }
    /// The running state of an empty sequence at s (a block boundary: the indexer starts a new block there): zeros,
    /// with the prompt's tokens before s (the PLE's last two tokens come from them).
    bool zero_checkpoint(core::ConversationCheckpoint& c, const std::vector<int32_t>& ids, int64_t s, std::string& error) {
        core::ConversationStateSizes z;
        if (!core::conversation_session_sizes(*g_, *ss_, z, error)) return false;
        c = core::ConversationCheckpoint{};
        c.ids.assign(ids.begin(), ids.begin() + s);
        c.gdn.assign(z.gdn, 0);
        c.ple.assign(ss_->ple_hist ? z.ple : 0, 0);
        c.tails.assign(layers() * z.tail, 0);
        c.dead.assign(layers() * z.dead, 0);
        c.block_pos.assign(layers() * z.block_pos, 0);
        return true;
    }

    std::unique_ptr<kvc::KvCacheProvider> cache_;
    int64_t k_;
    size_t max_anchors_;
    FILE* log_;
    core::SessionState* ss_ = nullptr;
    const core::ModelGeometry* g_ = nullptr;
    const core::QsaState* draft_ = nullptr;
    size_t block_bytes_ = 0;
    std::deque<Anchor> anchors_;
    uint64_t clock_ = 0;
    int64_t approx_from_ = -1;
    size_t prefetch_blocks_ = 0;
    Report rep_;
};

}  // namespace strata::program
