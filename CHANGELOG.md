# Changelog

## 2026-12-10 — MoE slot I/O: `readv_span` correctness

**Behavior change:** several silent-UB paths now throw `std::runtime_error`
instead of continuing with corrupt data. Callers of `read_expert_directv`
must handle exceptions that were not possible before (negative expert/slot,
null tensor data, offset/range overflow).

### Fixes

- R2.4 dangling pointer: `thread_local` dummy scratch that stays alive through
  `readv_span`.
- Data race on the old static scratch: scratch is now per-thread.
- Dummy destination overlap: each scatter segment gets a disjoint region in
  the thread-local scratch (plan B).

### Correctness

- End-exclusive offset: the last byte (`offset + total - 1`) is validated,
  not the exclusive end.
- POSIX: `preadv` chunked at `SSIZE_MAX` to avoid `EINVAL`; `EINTR` retried.
- Windows: sequential `_read` across segments, `INT_MAX` chunking, `io_mutex`
  held across seek plus reads.
- Validation runs before the I/O counters are updated.
- Overflow guards for `offset + total`, `base + expert * stride`,
  `slot * len`, and `n * max_exp`.

### Safety

- Reentrancy guard on the thread-local dummy scratch (fail-fast, Option C):
  a nested dummy read on the same thread throws instead of silently reallocating
  memory under in-flight segments.

### Verified

- MSVC build: PASS.
- Unit tests (MSVC, `ctest -L main`): PASS.
- POSIX build/runtime: GitHub Actions (see CI run for the `fix/moe-readv-span`
  commit).
- Real MoE model smoke: SKIP — no available GGUF has `n_expert > 0`;
  accepted by Owner (Q2=C, static review + staging monitor).
