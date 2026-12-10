# MoE slot I/O

`src/llama-moe-slot.cpp` loads packed MoE expert rows from the GGUF file directly
into slot tensors. The I/O path has three modes, selected by the runtime.

## Modes

| Mode | Name | Destination |
|---:|---|---|
| 0 | normal | Expert slot tensors (`b.tensor->data + slot * bytes_per_expert`) |
| 1 | dummy | Thread-local scratch; real disk read, no tensor writes (benchmark I/O) |
| 2 | no-IO | No disk read; only accounting, so structural overhead can be isolated |

## Thread-local footprint

The dummy scratch is `thread_local` and lives until the thread exits. It grows
to `n * max_exp` where `n <= 8` is the number of packed families and `max_exp`
is the largest `bytes_per_expert`. It never shrinks, so a thread that once saw a
large layer keeps that buffer.

Each segment gets a disjoint region at `scratch + i * max_exp`; segments never
overlap even when `bytes_per_expert` differs between families.

## Reentrancy invariant

`readv_span` must not call back into `read_expert_directv`. A nested dummy read
on the same thread would resize the scratch while the outer call still holds
pointers into it. `dummy_scratch_guard` is declared at function scope (so it
outlives `readv_span`) and fails fast with
`"MoE dummy scratch reentrancy detected"` if the invariant is broken.

If a future callback is added inside `readv_span`, widen or replace the guard;
fail-fast is a safety net, not a substitute for the invariant.

## POSIX vs Windows

| Platform | Read mechanism | Locking |
|---|---|---|
| POSIX | `preadv` with explicit offset, chunked at `SSIZE_MAX`, `EINTR` retried | No shared file position, no span lock |
| Windows | `_lseeki64` + sequential `_read` per segment (chunked at `INT_MAX`) | `io_mutex` held across seek plus all reads of the span |

Both paths validate the requested range before touching `io_bytes_all` /
`io_calls_all`. The last byte read is `offset + total - 1`; a span may end
exactly at the OS offset maximum. Counters record requested bytes and one call,
not completed bytes.
