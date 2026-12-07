# third_party/polycache: PolyCache's block cache, frozen (proof of concept)

The cache behind `strata --serve --block-cache DIR` (`src/program/block_track.hpp`): a tree of immutable 128-token blocks of K/V rows,
named by a hash chain over the tokens and a compatibility key, in two tiers (RAM, least recently used out first, and append-only segment
files on disk written by a thread of its own). `KvCacheProvider` (`src/kv_cache_provider.hpp`) is the whole contract: token ids, the rows
as opaque bytes and the key. No engine type crosses it, and no recurrent state goes through it; the engine keeps those in its own
checkpoints.

pin: 0689cf1f43be6de7a5cd926b72db003037bcfbda

Upstream: https://github.com/Bloodis94/PolyCache (the `src/` folder at that commit; Mon Dec 7 2026). There are no Strata edits: the three
files below are byte-identical to the pin (LF line ends).

**Licence: not chosen yet.** The PolyCache author has not picked a licence (its README says "Da decidere", to be decided), so there is no
`LICENSE` beside this file. This has to be settled, and a `LICENSE` added here, before this folder can ship in a release or be merged.

## What is here and what is not

- **Here:** `src/kv_cache_provider.hpp` (the contract), `src/block_cache.hpp` and `src/block_cache.cpp` (the two-tier block tree,
  `make_block_cache`). The `strata` target of `cmake/strata_gpu_engine.cmake` compiles `block_cache.cpp` and puts `src/` on its include
  path; it does so on Linux only, because the disk tier calls Linux I/O (`pread` / `pwrite`, `fdatasync`, `posix_fadvise`, the
  `ioprio_set` and `gettid` system calls). A build for another system (Windows, the Metal build) compiles without it and refuses
  `--block-cache` at start.
- **Not here:** PolyCache's `CMakeLists.txt`, `README.md`, `tests/` (`block_cache_test.cpp` runs without a GPU) and
  `src/block_resume.hpp` (the engine-side resume logic as a library; this engine has its own in `src/program/block_track.hpp`).

## Updating

Copy the three files from a newer PolyCache commit unchanged, set the pin above to that commit and refresh the hashes below
(`sha256sum src/*`). `tools/check_vendored.py` does not read this manifest: its list of vendored trees is fixed.

<!-- vendored-files:begin -->
```
# kind sha256 upstream-sha256 path (relative to third_party/polycache)
upstream 364d5a7074220e54a007d35a45ecaa7ce5f414eb38bb53d88486a3bda9e0a3a9 364d5a7074220e54a007d35a45ecaa7ce5f414eb38bb53d88486a3bda9e0a3a9 src/block_cache.cpp
upstream c15af4b286bdb28fe19098f0e56b3b57d6aa0582b5a42311d7dd56dc362f45c0 c15af4b286bdb28fe19098f0e56b3b57d6aa0582b5a42311d7dd56dc362f45c0 src/block_cache.hpp
upstream e96a0b9129c2840c58d8c3102606e2e7449a3da89a0a668b0d839d731a9b0038 e96a0b9129c2840c58d8c3102606e2e7449a3da89a0a668b0d839d731a9b0038 src/kv_cache_provider.hpp
```
<!-- vendored-files:end -->
