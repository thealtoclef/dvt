# Domain Context — ChunkHash

## Terms

- **ChunkHash validation**: pushdown hash-diff between a source (single source of truth) and a target replica over a filtered key range. Emits counts and differing-key evidence. Detects; never repairs.
- **Source / Target**: source is the single source of truth; target is a replica maintained by an ELT process (incremental checkpoint, not CDC).
- **Diff classes**: every differing row classifies into exactly one of:
  - `only_in_source` — key exists in source, absent in target. For the owner's ELT: incremental checkpoint missed it (e.g. late-arriving updates).
  - `only_in_target` — key exists in target, absent in source. For the owner's ELT: deleted in source after extraction; replicated deletes are impossible without CDC.
  - `mismatch` — key exists on both sides; compared-column hash differs.
- **Diff evidence**: the classified differing keys a run reports. Complete within the validated range; may be truncated to a sample in the result frame.
- **Repair**: downstream action taken on diff evidence (merge `only_in_source` into target, soft-delete `only_in_target` in Doris). Explicitly out of scope for the validation tool.
- **Downloaded row**: the `(primary_keys, row_hash)` pair fetched from each side for a mismatching chunk. Does not include compared-column values.
- **Budget**: opt-in discovery cap on differences found (`--max-diff-rows`,
  reladiff `--limit` equivalent), default unlimited. A run that trips it ends
  with an explicit terminal marker — never a silently truncated diff.
- **Diff emission**: streaming, keys-only output of every classified differing
  row (JSONL via `--emit-diff-file`), unbounded by default. The complete
  machine-readable counterpart to diff evidence; ends with a terminal marker
  when a run stops early.
- **Budget**: opt-in discovery cap (`--max-diff-rows`, reladiff `--limit`
  equivalent). Not a memory guard — emission streams.
- **Expansion**: the bisection step that checksums all children of a
  mismatching range in one grouped query, uniform across engines.
- **Boundary derivation**: the bisection step that finds interior split
  points; keyset offset sampling on PK indexes, grouped aggregate only where
  an engine's limits force it.
