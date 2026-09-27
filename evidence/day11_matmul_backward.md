# Day 11 — Matmul backward: implementation and one bug found

## Design choices (recorded for the commit message)

1. **Kernel called:** the batched `matmul` from `matmul.rs`. It calls
   `matmul_naive` per batch internally. The Day 7 blocked and Day 8
   parallel versions are rank-2 only, so going batched via the wrapper
   is shorter than hand-rolling the loop. Day 12's gradient checker is
   slow enough already; correctness first.

2. **Batching in the arm:** rely on the batched kernel's loop, not a
   hand-rolled Rust loop. Two calls to `tensor_matmul` per
   non-leaf arm (grad_a and grad_b), each one auto-batches.

3. **Error handling:** `.expect("MatMul backward: …")` with messages
   that name the operation. Returning `Result` from `backward` would
   change every existing caller, and `?` doesn't work inside a
   function returning `()`.

4. **Strided inputs:** the underlying `matmul` calls
   `contiguous().reshape()` on each per-batch chunk, so transposed
   views are read correctly. **No `.contiguous()` in the autograd
   arm itself.** The transposes (`b.transpose(rank-2, rank-1)` and
   the same on `x`) are zero-copy views — Day 3 + Day 6 paying off.

## The rule, in one paragraph

For `c = x @ y`:

- `grad_a = grad @ yᵀ`
- `grad_b = xᵀ @ grad`

For batched, the batched `matmul` handles the leading axes. Each
result is then `unbroadcast`ed back to the operand's actual shape, so
the broadcast case `[1, 3, 4] @ [2, 4, 5]` reduces `[2, 3, 4]` down
to `[1, 3, 4]` by summing axis 0 (with `keepdim = true` to preserve
the size-1 slot the source had).

## The bug Day 11 caught in `sum_axes`

`matmul_backward_batched` (broadcast case) failed with values that
were wrong by a factor that didn't track shapes. The shape came out
right; the values didn't. The elementwise trace showed: every
`ga[i, j, 0..4]` was identical — `ga` had each row repeated four
times.

The bug: in `Tensor::sum_axes`, the loop that builds `in_idx` was
incrementing an `out_pos` counter every time it visited a kept axis.
That works under `keepdim = false` (the output's kept axes line up
in the same relative positions as the input's), but breaks under
`keepdim = true`. With keepdim, the reduced axis of the output sits
at position `i` in `out_idx`, but its value is always 0 (size 1).
Reading from `out_idx[i]` for a kept input axis would get 0 instead
of the kept output value at position `i` in the kept slice — so
every kept output value was effectively 0 except for the one at
position 0, which then gets read four times because of the
`out_pos` increment.

The fix is a precomputed `input_to_out: Vec<Option<usize>>` mapping
that records, for each input axis, exactly where its value lives in
`out_idx` — accounting for the keepdim boolean:

```rust
for (i, slot) in input_to_out.iter_mut().enumerate() {
    if !reduced.contains(&i) {
        let out_pos = if keepdim { i } else { kept_count };
        *slot = Some(out_pos);
        kept_count += 1;
    }
}
```

The lesson's "always check the broadcast case" paid off immediately:
the `[1, 3, 4] @ [2, 4, 5]` test caught this on the first run,
not on Day 21's first non-square batch.

## Tests

```
day11 matmul_backward_shapes           ... ok
day11 matmul_backward_2x2_by_hand      ... ok
day11 matmul_backward_batched         ... ok
all days (1 to 11)                    ... 54 passed; 0 failed
clippy                                 ... clean
```

## What this enables

Day 11 was specifically the rule that gradient-checker (Day 12) and
gradient-checker-driven dropout (Phase 2) need at every parameter.
Writing one arm correctly is what unlocks the rest of the project.
