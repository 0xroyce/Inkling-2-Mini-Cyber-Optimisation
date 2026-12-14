# Explaining the Riemann hypothesis on an M3 Max

Cyber-Tiel gave the strongest short answer in this test. With the prompt below and `--no-thinking`, it started answering in **0.30 s** and finished in **1.40 s**. It used 76 words. Inkling took 3.53 s and used 132 words despite the 80-word limit. Each model saw this particular prompt once.

## Try it locally

From the repository root with the local model pack installed, start one server. Use `serve.sh` for Inkling.

```bash
CTX_SIZE=8192 ./serve-cyber-tiel.sh --ssd-session-cache off
```

In a second terminal in the same directory, run the client.

```bash
python3 clients/client_example.py --temperature 0 --no-thinking \
  "Explain the Riemann hypothesis in 80 words or fewer. Define a zero, distinguish trivial and nontrivial zeros, state the claim about the real part precisely, and say whether it is proven. Describe the connection to prime counting qualitatively, without an error formula."
```

### Cyber-Tiel’s answer, verbatim

> The Riemann zeta function ζ(s) has zeros where it equals zero. "Trivial" zeros occur at negative even integers (−2, −4, …). "Nontrivial" zeros lie in the critical strip 0 < Re(s) < 1. The hypothesis claims every nontrivial zero has real part exactly 1/2. It remains unproven. These zeros govern primes' distribution: each zero contributes an oscillation to the prime-counting function, so their placement controls how primes cluster, making RH a precise statement about prime regularity.

## Same-prompt speed comparison

> Explain the Riemann hypothesis in plain English to a curious high school student. State it precisely, explain why it matters for prime numbers, and say whether it has been proved. Keep your answer under 200 words.

| Model | Mode | First answer text | Total time | Generated tokens including reasoning | Server tokens/s |
|---|---|---:|---:|---:|---:|
| Cyber-Tiel FastGDN | default | 5.59 s | 7.97 s | 885 | 115.52 |
| Cyber-Tiel FastGDN | direct | 0.30 s | 2.73 s | 265 | 109.21 |
| Inkling Optimized-Speed | default | 5.88 s | 5.88 s | 306 | 55.17 |
| Inkling Optimized-Speed | direct | 0.42 s | 3.86 s | 168 | 47.48 |

The direct setting cut time to the first visible answer by **18.5×** on Cyber-Tiel and **14.1×** on Inkling. The complete answers arrived **2.92×** and **1.52×** faster respectively. Direct mode generated fewer tokens. It also changed the answers.

- **Cyber-Tiel** stated the hypothesis correctly in both modes. Its direct reply applied a square-root error estimate to the wrong comparison. The standard bound under the hypothesis compares the number of primes up to *x* with the logarithmic integral Li(*x*), with error O(√*x* log *x*). The default answer used Li(*x*) but glossed over the logarithmic factor and implied that disproving the hypothesis would disprove every result derived from it. That implication does not follow. See [Bombieri’s formal description, p. 4](https://www.claymath.org/wp-content/uploads/2022/05/riemann.pdf).
- **Inkling** omitted the real part ½ in direct mode. The default reply included it but claimed there would be no large prime gaps. There are arbitrarily long runs of composite numbers since every number from *n*! + 2 to *n*! + *n* is divisible by the corresponding integer from 2 to *n*. See [NIST on the zeros](https://dlmf.nist.gov/25.10) and the [Clay Mathematics Institute overview](https://www.claymath.org/millennium/riemann-hypothesis/).

## Measurement notes

[All 20 trials](26_riemann_hypothesis.json) include the four prompt variants, request options, visible text, cache counts and timings. One Inkling trial on the longer four-question variant hit the 2,048-token limit mid-sentence. The main prompt produced identical text on repeat for each model and mode.

The table uses the first uncached request per mode in sessions 2 and 3. Both servers launched in High Power Mode on AC, one at a time, with 36 GiB of unified memory, swap in use, MTPLX 2.13.3 and MLX 0.32.2. The earlier Cyber-Tiel session launched in Low Power Mode. Each server received a separate warmup question before measurement. Times exclude model loading. Repeats had different cache hits and are excluded from the table.

The benchmark used streaming chat completions with temperature 0, seed 42 and a 2,048-token ceiling. Direct mode uses the client’s `--no-thinking` settings, including a tokenizer-specific logit bias on Inkling. The client example above uses its normal 1,024-token ceiling. To compare the default mode, omit `--no-thinking`.
