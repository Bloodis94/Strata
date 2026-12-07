#pragma once
// include/strata/program/block_way.hpp - where a request's prompt is read from when the block cache is on
// (--block-cache, src/program/block_track.hpp): the decision alone, on plain numbers, so it is tested without a GPU
// (src/program/block_way_test.cpp).
//
// A resume point is a number of the prompt's first tokens whose state the engine can stand at; the prompt is read from
// there, so a point P reads n - P tokens, and P is at most n - 1 (the last token is always read).  The candidates:
//   - EXACT states: the live session the prompt continues, the deepest checkpoint of the serve loop's chain the prompt
//     starts with, the longest start of the prompt an idle --batch slot holds (the serve loop copies it back), and an
//     anchor (a running state kept at the end of an earlier answer; its blocks below come from the cache).  Among
//     them the furthest point wins; on a tie the one that moves least wins, in that order: live (nothing to do),
//     checkpoint (a restore), slot (a copy), anchor (blocks and a restore).
//   - REPLAY: r = the cache's whole blocks (at most n - 1, whole blocks), s = r - K rounded down to a block; the blocks
//     below s are loaded and the running state at s is rebuilt from empty, so the K tokens [s, r) are read again.
//     A replay is taken over an exact state only when it reads more than K + grain tokens fewer: its state is rebuilt,
//     not exact, it reloads blocks, and its gain has to exceed the K tokens it reads again plus one block.  With no
//     exact state a replay is taken whenever s > 0.
//   - FRESH: none of the above; the prompt is read from token 0.
#include <algorithm>
#include <cstdint>

namespace strata::program::block_way {

enum class Way { Live, Checkpoint, Slot, Anchor, Replay, Fresh };

inline const char* name(Way w) {
    switch (w) {
    case Way::Live: return "live";
    case Way::Checkpoint: return "checkpoint";
    case Way::Slot: return "slot";
    case Way::Anchor: return "anchor";
    case Way::Replay: return "replay";
    case Way::Fresh: return "fresh";
    }
    return "?";
}

struct Inputs {
    int64_t n = 0;             ///< the prompt's tokens
    int64_t live = -1;         ///< tokens of the live session the prompt starts with (-1: none)
    int64_t checkpoint = -1;   ///< the deepest checkpoint of the serve loop's chain the prompt starts with (-1: none)
    int64_t slot = -1;         ///< the longest start of the prompt an idle --batch slot holds (-1: none)
    int64_t anchor = -1;       ///< the furthest anchor the prompt starts with whose blocks below are cached (-1: none)
    int64_t blocks = 0;        ///< whole blocks of the prompt the cache holds, from its first token on
    int64_t grain = 128;       ///< tokens of a block
    int64_t replay = 128;      ///< K: the tokens a replay reads again
};

struct Choice {
    Way way = Way::Fresh;
    int64_t at = 0;            ///< the resume point: the prompt is read from here
    int64_t r = 0, s = 0;      ///< the replay's r and s (filled for every choice)
};

inline Choice choose(const Inputs& in) {
    Choice c;
    const int64_t cap = std::max<int64_t>(0, in.n - 1);
    c.r = std::min(std::max<int64_t>(in.blocks, 0) * in.grain, cap / in.grain * in.grain);
    c.s = std::max<int64_t>(0, (c.r - in.replay) / in.grain * in.grain);
    // the exact states in the order a tie goes; a point of 0 or past cap is no state
    const struct { Way way; int64_t at; } exact[] = {
        {Way::Live, in.live}, {Way::Checkpoint, in.checkpoint}, {Way::Slot, in.slot}, {Way::Anchor, in.anchor}};
    bool have = false;
    for (const auto& e : exact) {
        if (e.at <= 0 || e.at > cap) continue;
        if (!have || e.at > c.at) c.way = e.way, c.at = e.at, have = true;
    }
    const bool replay = have ? c.s - c.at > in.replay + in.grain : c.s > 0;
    if (replay) {
        c.way = Way::Replay;
        c.at = c.s;
    } else if (!have) {
        c.way = Way::Fresh;
        c.at = 0;
    }
    return c;
}

}  // namespace strata::program::block_way
