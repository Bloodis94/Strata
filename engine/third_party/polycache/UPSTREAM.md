# third_party/polycache: PolyCache's block cache, frozen (proof of concept)

The cache behind `strata --serve --block-cache DIR` (`src/program/block_track.hpp`): a tree of immutable 128-token blocks of K/V rows,
named by a hash chain over the tokens and a compatibility key, in two tiers (RAM, least recently used out first, and append-only segment
files on disk written by a thread of its own). `KvCacheProvider` (`src/kv_cache_provider.hpp`) is the whole contract: token ids, the rows
as opaque bytes and the key. No engine type crosses it, and no recurrent state goes through it; the engine keeps those in its own
checkpoints. `prefetch()` brings to RAM, on the cache's own thread, the blocks most likely needed after a given block (its child used most
recently, then that block's, and so on).

pin: 523c5a0975ef01e670f5df290322db687b6c6788

Tag: `v0.1.0-poc`.

Upstream: https://github.com/Bloodis94/PolyCache (the `src/` folder and `LICENSE` at that commit; Mon Dec 7 2026). There are no Strata
edits: the four files below are byte-identical to the pin (LF line ends).

Licence: MIT, Copyright (c) 2026 Alessandro Pirastru, in `LICENSE` beside this file (a copy of PolyCache's `LICENSE`).

## What is here and what is not

- **Here:** `src/kv_cache_provider.hpp` (the contract), `src/block_cache.hpp` and `src/block_cache.cpp` (the two-tier block tree,
  `make_block_cache`), `LICENSE`. The `strata` target of `cmake/strata_gpu_engine.cmake` compiles `block_cache.cpp` and puts `src/` on its
  include path; it does so on Linux only, because the disk tier calls Linux I/O (`pread` / `pwrite`, `fdatasync`, `posix_fadvise`, the
  `ioprio_set` and `gettid` system calls). A build for another system (Windows, the Metal build) compiles without it and refuses
  `--block-cache` at start.
- **Not here:** `src/block_resume.hpp` (PolyCache's engine-side resume logic, `BlockResume`, written for another engine's session
  interface). The `strata` engine does not use it: `src/program/block_track.hpp` (`BlockTrack`) is its own glue between the serve loop
  and `KvCacheProvider`. Also not here: PolyCache's `CMakeLists.txt`, `README.md` and `tests/` (`block_cache_test.cpp` and
  `block_resume_test.cpp` run without a GPU).

## Updating

Copy the four files from a newer PolyCache commit unchanged, set the pin above to that commit and refresh the hashes below
(`sha256sum LICENSE src/*`). `python tools/check_vendored.py` verifies the list below (no `--upstream` check: that option takes a
llama.cpp tree).

<!-- vendored-files:begin -->
```
# kind sha256 upstream-sha256 path (relative to third_party/polycache)
upstream f928997b0c311828dfb352409e467c6eea6fc770a458022f571273846ba22e73 f928997b0c311828dfb352409e467c6eea6fc770a458022f571273846ba22e73 LICENSE
upstream d71a04bc45357ae4879b252cc0f569013d4cbd3acd608bc4b0ee8c54fd807b8e d71a04bc45357ae4879b252cc0f569013d4cbd3acd608bc4b0ee8c54fd807b8e src/block_cache.cpp
upstream cbee7e10e63a1d79fd167d1cdc7ca337fe07263f0b9205dec53c42efa7df0ba2 cbee7e10e63a1d79fd167d1cdc7ca337fe07263f0b9205dec53c42efa7df0ba2 src/block_cache.hpp
upstream f0f2ee62c24a71c43f114b8ff5dca3e4af7402ddd5a363df4434105ab43398a2 f0f2ee62c24a71c43f114b8ff5dca3e4af7402ddd5a363df4434105ab43398a2 src/kv_cache_provider.hpp
```
<!-- vendored-files:end -->
