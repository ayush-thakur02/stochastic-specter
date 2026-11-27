# stochastic-specter

Reference implementations and statistical checks for LLM decoding strategies, written in
Rust with no external crates. The crate operates on plain logits vectors and a
deterministic RNG, so experiments are reproducible and do not require a model download.

## Why this exists

Decoding is often a list of flags. This project makes each transformation explicit:

- greedy and temperature sampling;
- top-k, top-p, min-p, typical, and eta truncation;
- Mirostat-style adaptive truncation with per-token state;
- repetition, frequency, presence, and no-repeat-n-gram penalties;
- entropy, KL divergence, distinct-n, chi-square, and mean/std summaries.

## Design overview

```text
logits -> penalties -> temperature -> softmax -> truncation -> renormalize -> sample
                                                     |
                                                     +-> Mirostat state update
```

All probability transformations renormalize after masking and reject zero-mass or
non-finite results. Greedy decoding bypasses sampling and chooses the highest penalized
logit.

### Strategies

| Strategy | Behavior |
|----------|----------|
| `greedy` | argmax of penalized logits |
| `temperature` | softmax of `logits / T` |
| `top-k` | keep the `k` highest probabilities |
| `top-p` | keep the smallest set whose cumulative mass reaches `p` |
| `min-p` | keep tokens with `p_i >= min_p * max(p)` |
| `typical` | keep tokens closest to the distribution's entropy until mass `typical_p` |
| `eta` | cap each probability at `eta`, then renormalize |
| `mirostat-v1` | top-k with `k` derived from the adaptive surprise target |
| `mirostat-v2` | keep tokens whose surprisal is below the adaptive target |

The Mirostat variants are simplified, documented approximations of the published
algorithms. They are not bit-for-bit reproductions and no quality claim is made.

## Build

Requirements: Rust 1.75 or newer. No external crates.

```bash
cargo build --release
```

## Usage

```bash
# Top-p sampling on synthetic logits
cargo run --release -- sample --vocab 64 --strategy top-p --top-p 0.9 \
  --temperature 0.8 --samples 20000 --seed 42

# Read logits from a whitespace-separated file
cargo run --release -- sample --logits logits.txt --strategy min-p --min-p 0.05

# Compare strategies on the same logits
cargo run --release -- compare --vocab 128 --samples 5000 --seed 7

# Statistics from counts
cargo run --release -- stats --counts "100,90,110,95,105"
```

Run `cargo run --release -- help` for all options.

### Example output

**Illustrative only** — not produced by executing the code in this environment.

```text
$ cargo run --release -- sample --vocab 64 --strategy top-p --top-p 0.9 --seed 42
command=sample vocab=64 samples=10000 strategy=top-p temperature=1.0000
base_entropy=3.812441
sample_entropy=3.104528
distinct_1=0.743200
chi_square=42.518300 dof=63
top_tokens=3:812,0:744,7:612,...
```

```text
$ cargo run --release -- stats --counts "100,90,110,95,105"
categories=5 total=500
entropy=1.608812
chi_square=2.500000 dof=4
```

The chi-square statistic is descriptive; no p-value is computed.

## Tests

```bash
cargo test
```

Coverage includes:

- greedy argmax, top-k support size, top-p/min-p/typical/eta normalization;
- deterministic sampling and Mirostat state;
- repetition and no-repeat-n-gram penalties;
- invalid configuration and empty input rejection;
- entropy, KL, chi-square, distinct-n, and mean/std known values.

Tests were authored but not executed in the authoring environment; no pass claim is made.

## Benchmarks

```bash
cargo run --release --bin bench
```

The harness measures samples per configuration for vocabularies 64, 512, and 4096 using
greedy, temperature, top-p, and top-k decoding. It prints median and p95 wall-clock time as
CSV:

```text
benchmark,vocab,samples,median_ms,p95_ms
greedy,64,20000,...
top_p,4096,20000,...
```

Results depend on hardware and compiler flags; no measurements are checked in.

## Limitations

- Synthetic logits are not an LLM; this project does not claim generation quality.
- Mirostat implementations are simplified adaptive schemes, not exact reproductions.
- Penalties are applied to the provided history slice; history management is the caller's
  responsibility.
- The chi-square helper returns a statistic and degrees of freedom, not a p-value.
- Single-threaded, CPU-only, `f64`.

## Future work

- Streaming logits and vocabulary metadata.
- Exact reference implementations for Mirostat v1/v2.
- Beam search and contrastive decoding.
- Bootstrap confidence intervals and p-values.
- Integration with a tiny local language model for end-to-end decoding tests.

## Project status

Initial implementation. Source, tests, benchmarks, and documentation were authored without
building or executing the project. CI compiles, lints, and tests on push. All example
numbers are illustrative.

## License

MIT. See [LICENSE](LICENSE).
