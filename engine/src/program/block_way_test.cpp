// src/program/block_way_test.cpp - where a prompt is read from with the block cache on (include/strata/program/block_way.hpp):
// the replay's r and s at and around block boundaries and at n - 1, the exact states' order on a tie, the replay's margin
// over an exact state, and the fresh read.  Header-only, CPU.
#include "strata/program/block_way.hpp"

#include <cstdint>
#include <cstdio>

using strata::program::block_way::choose;
using strata::program::block_way::Choice;
using strata::program::block_way::Inputs;
using strata::program::block_way::name;
using strata::program::block_way::Way;

namespace {
int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void expect(const char* what, const Inputs& in, Way way, int64_t at) {
    const Choice c = choose(in);
    const bool ok = c.way == way && c.at == at;
    if (!ok)
        std::printf("    got %s at %lld (r %lld, s %lld), want %s at %lld\n", name(c.way), (long long) c.at, (long long) c.r,
                    (long long) c.s, name(way), (long long) at);
    check(ok, what);
}

Inputs prompt(int64_t n, int64_t blocks) {
    Inputs in;
    in.n = n;
    in.blocks = blocks;
    return in;
}
}  // namespace

int main() {
    std::printf("block_way: the replay's r and s\n");
    {
        const Choice c = choose(prompt(100, 0));
        check(c.way == Way::Fresh && c.at == 0 && c.r == 0 && c.s == 0, "n < 128, nothing cached: fresh from 0");
    }
    {
        const Choice c = choose(prompt(200, 1));
        check(c.way == Way::Fresh && c.r == 128 && c.s == 0, "one block cached: r 128, s 0 -> fresh");
    }
    {
        const Choice c = choose(prompt(1280, 10));   // cap 1279: the 10th block would hold the last token
        check(c.way == Way::Replay && c.r == 1152 && c.s == 1024 && c.at == 1024, "n = 10 x 128, 10 blocks: r 1152, s 1024");
    }
    {
        const Choice c = choose(prompt(1281, 10));   // cap 1280: every cached block counts
        check(c.way == Way::Replay && c.r == 1280 && c.s == 1152, "n = 10 x 128 + 1, 10 blocks: r 1280, s 1152");
    }
    {
        const Choice c = choose(prompt(1281, 50));   // more blocks than the prompt has (a longer sequence was cached)
        check(c.r == 1280 && c.s == 1152, "blocks past the prompt: r stops at the prompt's whole blocks");
    }
    {
        Inputs in = prompt(1281, 10);
        in.replay = 0;
        const Choice c = choose(in);
        check(c.way == Way::Replay && c.s == 1280, "K = 0: s = r");
    }

    std::printf("block_way: exact states and their order on a tie\n");
    {
        Inputs in = prompt(1000, 0);
        in.live = 500;
        expect("live alone", in, Way::Live, 500);
        in.checkpoint = 500;
        expect("live and a checkpoint at the same point: live", in, Way::Live, 500);
        in.checkpoint = 600;
        expect("a deeper checkpoint wins over live", in, Way::Checkpoint, 600);
        in.slot = 600;
        expect("a slot at the checkpoint's point: checkpoint", in, Way::Checkpoint, 600);
        in.slot = 700;
        expect("a deeper slot wins", in, Way::Slot, 700);
        in.anchor = 700;
        expect("an anchor at the slot's point: slot", in, Way::Slot, 700);
        in.anchor = 800;
        expect("a deeper anchor wins", in, Way::Anchor, 800);
    }
    {
        Inputs in = prompt(1000, 0);
        in.live = 1000;   // the whole prompt: past cap
        in.checkpoint = 0;
        expect("live past n - 1 and a checkpoint at 0 are no states", in, Way::Fresh, 0);
        in.live = 999;
        expect("live at n - 1", in, Way::Live, 999);
    }

    std::printf("block_way: a replay over an exact state needs more than K + 128 tokens fewer\n");
    {
        // n 4097, 32 blocks: r 4096, s 3968
        Inputs in = prompt(4097, 32);
        in.live = 3968 - 256;   // s - live = 256 = K + grain: not more
        expect("replay saves exactly K + 128: live stays", in, Way::Live, 3712);
        in.live = 3968 - 257;
        expect("replay saves K + 129: replay", in, Way::Replay, 3968);
        in.live = -1;
        in.checkpoint = 3800;
        expect("a checkpoint 168 tokens short of s: checkpoint", in, Way::Checkpoint, 3800);
        in.checkpoint = -1;
        in.anchor = 3720;
        expect("an anchor 248 tokens short of s: anchor", in, Way::Anchor, 3720);
        in.anchor = 3700;
        expect("an anchor 268 tokens short of s: replay", in, Way::Replay, 3968);
        in.anchor = -1;
        expect("no exact state: replay", in, Way::Replay, 3968);
    }
    {
        // the measured case: a 16069-token prompt sent again, its turn checkpoint at 16064, 124 blocks cached
        Inputs in = prompt(16069, 125);
        in.checkpoint = 16064;
        expect("the same prompt again: the turn checkpoint (5 tokens read)", in, Way::Checkpoint, 16064);
    }
    {
        // the measured case: a short request left 8060 tokens live, the cache holds the 24148-token prompt's 188 blocks
        Inputs in = prompt(24148, 188);
        in.live = 8060;
        expect("short request, then the long one the cache holds: replay", in, Way::Replay, 23936);
    }

    if (g_fail) {
        std::printf("block_way_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("block_way_test: all passed\n");
    return 0;
}
