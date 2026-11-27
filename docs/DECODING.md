# stochastic-specter decoding notes

## 1. From logits to probabilities

For logits `z` and temperature `T > 0`:

```text
p_i = exp(z_i / T) / sum_j exp(z_j / T)
```

The implementation subtracts `max(z/T)` before exponentiating. Negative infinity entries
are allowed and become zero probability; `NaN` and positive infinity are rejected.

## 2. Penalties

Penalties are applied to logits before temperature and truncation.

### Repetition penalty

For every distinct token present in the history:

```text
z_i > 0: z_i <- z_i / penalty
z_i <= 0: z_i <- z_i * penalty
```

### Frequency and presence penalties

```text
z_i <- z_i - frequency_penalty * count(i)
z_i <- z_i - presence_penalty * 1[count(i) > 0]
```

### No-repeat n-gram

The last `n-1` tokens form a prefix. Every occurrence of that prefix in the history
identifies a token that followed it; those tokens are masked to `-inf`. For `n = 1`, all
previously seen tokens are masked.

## 3. Truncation

### Top-k

Sort descending by probability and keep the first `k` entries. Remaining entries become
zero, then the vector is renormalized.

### Top-p

Sort descending and keep entries until the cumulative probability reaches `p`. The entry
that crosses the boundary is included. Renormalize the kept entries.

### Min-p

Keep entries with

```text
p_i >= min_p * max_j p_j
```

then renormalize.

### Typical

Let `H` be the entropy of the distribution. Score each token by

```text
score_i = | -log p_i - H |
```

Sort ascending and keep entries until cumulative mass reaches `typical_p`. This selects
tokens whose surprisal is close to the distribution's average surprise.

### Eta

Cap every probability at `eta` and renormalize. This limits the influence of very
confident tokens.

## 4. Mirostat-style adaptive truncation

The sampler maintains a surprise target `mu`, initialized to `2 * tau`.

### Simplified v1

Use top-k with

```text
k = max(1, round(exp(mu)))
```

then sample and update:

```text
mu <- max(0, mu - eta * (surprisal(token) - tau))
```

### Simplified v2

Keep tokens whose surprisal `-log p_i` is at most `mu`; if none qualify, keep the most
likely token. Sample and apply the same update.

These are documented approximations. They preserve the adaptive feedback loop but do not
claim exact equivalence to published Mirostat implementations.

## 5. Statistical summaries

- **Entropy** (nats): `-sum p_i log p_i`.
- **KL divergence**: `sum p_i log(p_i / q_i)`, with zero-q mass treated as an error when
  `p_i > 0`.
- **Distinct-n**: unique n-grams divided by total n-grams.
- **Chi-square against uniform**: `sum (observed - expected)^2 / expected`, with
  `dof = categories - 1`.
- **Mean/std**: population standard deviation.

The chi-square value is descriptive. The crate does not include a p-value or a critical
value table.

## 6. Determinism

The RNG is PCG32 seeded explicitly. Sampling iterates the probability vector in index
order, so the same seed, logits, history, and configuration produce the same sequence.
Mirostat state is part of the sampler and therefore part of the deterministic state.

## 7. Limitations

- No model or tokenizer is included; logits are supplied by the caller.
- Truncation sorts the full vocabulary on each sample; this is intended for experiments.
- Penalties are applied to the supplied history; context-window management is external.
- No beam search, contrastive decoding, or grammar constraints.
- Statistical helpers are descriptive, not a full hypothesis-testing library.
