# Section 6.3 benchmark: new simulation settings (two-star, n = 7)

Version 3 (final). Goal: carry out the revision memo's exact-benchmark plan with the smallest set of runs that answers each of its questions. Everything here is appended. Existing scripts, stored results, and the sampler's default behavior stay unchanged.

Suggested location in the repo: `two-star-n7/benchmark/PLAN.md`. All new scripts and outputs go under `two-star-n7/benchmark/`.

Naming: this plan writes theta for the natural parameter; the repo calls it eta (`samples_eta`, `start_eta`).

---

## 0. Ground rules

- Every chain: 1,000 burn-in + 99,000 retained iterations, 20 replicates (same as the paper). The binary writes every iteration; R drops the first 1,000, as `05_run_hmc_replicates.R` does.
- Diagnostics are computed exactly by enumeration over the 144 attainable (e, t) pairs, never from simulated networks. The predictive interior probability always uses the **true** hull, even for chains that use an estimated hull internally.
- A tuning block is one (observation, p, eps, L). Within a block, every variant and every N shares the same mass matrix, step size, trajectory length, 20 start points, and 20 replicate seeds.
- Sampler changes are opt-in flags. With no new flags the new binary must reproduce the old binary bit for bit (test R1).
- Store per-chain diagnostics plus every 10th retained draw. Delete raw chain text after a successful parse (keep a switch to retain it).
- Runs are resumable: skip any (config, replicate) whose output file exists.

---

## 1. Shared objects

**144-pair table** `benchmark/data/g7_table.txt` with columns `e t f interior`.
Build from `data/g7.RData` and `data/g7kstars.RData` with the same aggregation as `05_run_hmc_replicates.R` (`edges <- rowSums(g7)`, `twostars = g7kstars[,3]`). This reproduces an independent enumeration of all 2^21 graphs exactly. Compute `interior` with an exact integer convex-hull test (strictly inside every hull edge). Do not use `data/inhull.RDS`; it is a 2101 x 2101 mu-grid indicator, not a 144-pair table.

Checks (all verified independently):
- 144 rows, sum of f = 2,097,152; 122 interior, 22 boundary.
- Hull vertices: (0,0), (3,0), (4,1), (7,7), (10,19), (11,24), (14,42), (17,66), (18,75), (21,105). The upper edge is the chord from (0,0) to (21,105), because t <= 5e with equality only for the empty and complete graphs. So the boundary is exactly one minimum-t state per edge count e = 0..21.
- (7,14), (7,8), (7,17) are all interior, with f = 3,990, 10,500, 105.

**Exact functionals of theta**, vectorized as matrix operations over many thetas at once:
r_k(theta) = f_k exp(theta' g_k) / Z(theta); mu(theta) = sum_k r_k g_k; a_C(theta) = sum_k r_k interior_k; lower tail P_theta(e <= 1); upper tail P_theta(e >= 20); Var_theta(g_j). Compute in log space (log-sum-exp). Do not reuse the per-row `RcppERGM::EtaToMu` loop from `05_run_hmc_replicates.R`; across 960 chains it would take hours.

**Observed graphs**, in the same format as `data/g7.txt` (a `graphformat 1` line, an `nnodes 7` line, then the 7 x 7 adjacency matrix):
- (7,14): existing `data/g7.txt`.
- (7,8): 6-cycle 0-1-2-3-4-5-0 plus edge 0-6.
- (7,17): star centered at node 0 with leaves 1..6, plus edge 1-2.
Assert each file's (e, t) after writing.

**Tuning used everywhere except S1b and the S5 reruns** (S5 keeps production's own adaptive tuning): the production mass matrix hardcoded in `src/hmc.c`, with p = 1 at eps = 1.57, L = 1 and p = 10 at eps = 0.27, L = 6 (medians of the stored production chains). Starts: 20 draws from N(exact posterior mode, M^-1 / 4) for that observation and prior, generated with `MASS::mvrnorm` and `sample.int` seeds after `set.seed(3000)`, as in `05_run_hmc_replicates.R` (which centers on the MPLE instead).

**Pilot hulls C_r** (r = 1..20): 100,000 iid exact draws from r(theta_MPLE) with seed r, theta_MPLE = (-3.0385268905675438, 0.6771034983042240), the (7,14) MPLE. Keep the distinct points and freeze. This matches the production warm-start size.

---

## 2. Settings

### S0. Exact reference posteriors (no MCMC)
Answers: what the target is, and how accurate its numerical integration is (memo section 1).

- Posterior on a theta-grid, proportional to exp(theta' g_obs) / Z(theta) x prior(theta), where prior is a_C(theta)^p (flat baseline), N(0, 100 I), or uniform on [-4, 2] x [-0.05, 1].
- Default grid [-12, 14] x [-4, 2.5], spacing 0.02 x 0.005.
- (7,8): box [-10, 40] x [-14, 3], spacing 0.05 x 0.0125. The default box truncates it. Its edge mass at p = 1 is 3.9e-9, close to the limit below, so the enlarge rule may trigger, which is fine.
- Uniform prior: cell-centered grid inside its box, spacing 0.005 x 0.00125. This is converged to 4 digits; a generic grid drifts in the third digit at the hard edge.
- Rule: assert posterior mass in the outermost ring of cells < 1e-8; otherwise enlarge the box by 50% and recompute.
- Needed: (7,14) x {ND p=1, ND p=10, normal, uniform}; (7,8) and (7,17) x {ND p=1, ND p=10}.
- Save per reference: grid weights; mean and SD of mu_e and mu_t; E[a_C]; both tails; MSE_mu and predictive MSE (section 3, item 7); posterior mode; 50% and 80% HPD cell masks; a function that draws iid thetas from the grid (uniform jitter within cells).
- Refinement check (supplement): for the four (7,14) references, recompute at 2x coarser spacing, and at 2x finer spacing on a 50% larger box. Report the largest change in each summary.

Acceptance targets (independent Python check; means and SDs are stable to 4 digits under refinement, and a noise-free exact HMC run reproduces the (7,14) ND p=1 values to within 0.007 SD):

| obs | prior | E[mu_e] | E[mu_t] | SD mu_e | SD mu_t | E[a_C] | P(e<=1) | P(e>=20) |
|---|---|---|---|---|---|---|---|---|
| (7,14) | ND p=1 | 7.195 | 14.339 | 2.472 | 10.668 | 0.8751 | 0.0361 | 0.00507 |
| (7,14) | ND p=10 | 7.975 | 16.689 | 2.053 | 9.168 | 0.9231 | 0.0105 | 0.00170 |
| (7,14) | normal | 7.008 | 14.000 | 2.648 | 11.414 | 0.8552 | 0.0508 | 0.00731 |
| (7,14) | uniform | 7.003 | 15.792 | 3.129 | 13.659 | 0.8426 | 0.0807 | 0.01217 |
| (7,8) | ND p=1 | 7.015 | 8.465 | 0.804 | 2.654 | 0.4348 | 0.0002 | 0.000004 |
| (7,8) | ND p=10 | 7.362 | 11.513 | 1.316 | 5.080 | 0.8106 | 0.0013 | 0.00005 |
| (7,17) | ND p=1 | 7.319 | 17.185 | 3.126 | 14.308 | 0.8436 | 0.0744 | 0.0158 |
| (7,17) | ND p=10 | 8.268 | 19.009 | 2.277 | 10.535 | 0.9265 | 0.0172 | 0.0040 |

Cross-check against the companion paper's exact medians: p=1 (6.98, 11.55), p=10 (7.75, 14.55). The theta-grid gives (6.99, 11.6) and (7.76, 14.58). Medians move by about 0.05 in mu_t with grid spacing, so compare means for acceptance.

### S1. Controlled variants A to D (main benchmark)
Answers: memo section 2 (A vs reference, B vs A, C vs B, D vs C) and the error-versus-N question.

| Variant | Prior value and gradient | Hull | Auxiliary statistics |
|---|---|---|---|
| A | exact (enumeration) | true | exact iid draws from r(theta) |
| B | Eq. (14), importance sampling | true | exact iid draws |
| C | Eq. (14) | frozen pilot hull C_r | exact iid draws |
| D | Eq. (14) | same C_r as C | TNT (burn-in 500, gap 100) |

- Observation (7,14); p in {1, 10}; N in {10, 50, 200}; production tuning (section 1). The p = 10 block runs 6-step trajectories, so it is one of the memo's controlled multi-step experiments.
- Runs: 4 variants x 3 N x 2 p = 24 configs x 20 = 480 chains.
- Extension rule (memo section 4), exact-draw variants A to C only: if any principal error changes between N = 50 and N = 200 by more than 2 SE of that difference, add N = 800 for that variant and p. For D, report the trend over N = 10, 50, 200 without extending (N = 800 with TNT would cost about 11 CPU-hours per config at p = 10).
- Note for interpretation: in D, a larger N also lengthens the inner TNT chain, because the N draws are taken sequentially 101 proposals apart.

### S1b. Step-size control at p = 1
Answers: memo section 4 (multi-step trajectory) and section 7 question 4 (which settings are accurate enough).

Why it is needed: the production p = 1 tuning takes one leapfrog step of about 1.6. A prototype of variant A shows that this leaves a bias N barely reduces (mu_t error +0.074, +0.051, +0.034 SD at N = 10, 200, 2000), while four steps of 0.39 with the same integration time remove it. The stored production chains show the same effect (section 7). Without this block, S1's p = 1 results show an error that does not respond to N and has no explanation.

- (7,14), p = 1, eps = 0.39, L = 4.
- Variant A at N in {10, 200}.
- Production mode with these fixed eps and L, N = 10, TNT: for ND p = 1 (adaptive hull from `data/ndg_prior.txt`, Eq. (14) prior) and for the normal prior (analytic prior, no hull). This gives the Gaussian control at matched tuning.
- Starts and seeds: same as S1 p = 1 (normal prior uses its own exact mode).
- Runs: 4 configs x 20 = 80 chains, all cheap.

### S2. Exact hull distortion (no MCMC)
Answers: memo section 3, how much an estimated hull changes the target itself and when that matters.

- Observation (7,14). Pilot sizes m in {10^3, 10^4, 10^5}, 20 seeded pilots each, all drawn exactly at theta_MPLE. The m = 10^5 pilots are exactly the C_r used in S1.
- For each pilot and p in {1, 10}:
  - number of the 144 states misclassified (only "true interior shown as not interior" can occur, since the pilot hull sits inside the true hull);
  - posterior predictive probability of the misclassified states under the reference;
  - the exact posterior under the pilot hull, proportional to L(theta; y) a_pilot(theta)^p, on the S0 grid, and its distortion E_pilot[h] - E_ref[h] for every diagnostic h.
- Decomposition for S1 variants C and D, per replicate (memo Eq. 4): total error = (chain estimate - E_pilot_r[h]) + (E_pilot_r[h] - E_ref[h]).
- Vectorize over pilots: compute R_chunk %*% indicator_matrix (144 x pilots) once per grid chunk.

### S3. Robustness observations
Answers: memo section 4 robustness cases, using the method as it is actually run.

- (7,8) and (7,17); p in {1, 10}; N in {10, 200}; production tuning (section 1). Two variants:
  - A (exact prior, exact draws), the noisy-likelihood baseline;
  - production mode: adaptive hull warm-started from `data/ndg_prior.txt`, TNT starting at the new observed graph, Eq. (14) prior, with `hull_dump_at=0,10,100,1000,10000,99999` (same schedule as S5).
- Why not variant D here: the frozen (7,14) pilots miss almost every interior state near (7,8). Under the (7,8) p = 1 posterior the pilot interior probability is 0.04 against a true 0.435, and 79% of 10-draw batches contain no interior state, which makes the estimated prior log 0. The graphs' own MPLEs are no better: the (7,8) MPLE (98.6, -33.2) puts all mass on (7,7), and the (7,17) MPLE (-7.67, 1.99) puts essentially all mass on the complete graph. The adaptive hull avoids both problems. A prototype of this production mode (with exact draws) ends with 0 or 1 misclassified states and acceptance 0.54 to 0.80.
- Runs: 2 obs x 2 p x 2 variants x 2 N = 16 configs x 20 = 320 chains.

### S4. Inner-simulation effort
Answers: memo section 4, whether finite TNT simulation matters.

- Variant D, (7,14), N = 10, p in {1, 10}, TNT effort x25 (burn-in 12,500, gap 2,500), compared with x1 from S1.
- Simplification from the memo: add x5 (burn-in 2,500, gap 500) only if x1 and x25 differ by more than 2 SE of the difference.
- Runs: 2 configs x 20 = 40 chains.

### S5. Production implementation, assessed separately
Answers: memo sections 2 and 3, adaptive tuning and expanding hull, plus the Gaussian and uniform controls.

- Re-score the stored `results/posterior-20rep-{ndg-p1, ndg-p10, normal, uniform}.RDS` against the S0 references. No new runs. These become the production rows and the Gaussian and uniform control rows.
- Hull recovery: rerun production p=1 and p=10 with the stored seeds and start points (`c_seed`, `start_eta` in the RDS) plus `hull_dump_at=0,10,100,1000,10000,99999`. Report misclassified states at each checkpoint. If the rerun does not reproduce the stored chains exactly (for example because the warm-start pool or compiler changed), keep it as a fresh production run; the hull result does not depend on matching.
- Runs: 2 configs x 20 = 40 chains.

---

## 3. Diagnostics (per chain, exact)

For retained draws theta^(s):
1. Standardized location error: (mean_s mu_j(theta^(s)) - E_ref[mu_j]) / SD_ref[mu_j], for j = e, t.
2. Share of draws inside the reference 50% and 80% HPD regions. These regions are defined in theta-space on the S0 grid (cell lookup; outside the box counts as outside).
3. Error in E[a_C(theta) | y], true hull.
4. Errors in P(e(Y_new) <= 1 | y) and P(e(Y_new) >= 20 | y).
5. Acceptance rate; ESS of mu_e and mu_t (`coda::effectiveSize`); runtime; auxiliary networks per iteration N(L+1); for TNT, proposals per iteration (L+1)(burn-in + N(gap+1)).
6. Secondary, per config: KL(reference || pooled draws of all 20 replicates) on 100 x 100 theta-bins over the reference 99.99% bounding box with +0.5 pseudo-counts, plus the same estimator on the same number of iid reference draws as the numerical baseline.
7. Supplement only: posterior means and medians of mu; MSE_mu,j = E[(mu_j(theta) - g_j,obs)^2]; predictive MSE_j = MSE_mu,j + E[Var_theta(g_j)].

Config level: mean over the 20 replicates (bias), between-replicate SD, SE = SD / sqrt(20).

---

## 4. Sampler changes (`two-star-n7/src/`, opt-in)

Parse optional `key=value` arguments after the 18 positional ones (`args[19]` onward). The driver currently rejects anything but 19 arguments (`if(nargs!=19)` in `hmc_driver.c`); relax it to `nargs < 19`. Defaults reproduce current behavior exactly.

| Flag | Effect |
|---|---|
| `ndraws=N` | auxiliary draws per call (currently hardcoded 10 in `hmc_driver.c`); pass to `tnt_create2` so `samp_stats` is sized correctly |
| `burnin=B` | TNT burn-in (currently hardcoded 500); gap stays positional |
| `eps=E L=K` | fixed step size and trajectory length from iteration 0; skip the active dual-averaging block (`i < 1000`, the second one; the first is commented out) and the `i == 1000` block. Print one line in the `i == 1000` stdout format so `parse_stdout` in the R script records eps and L instead of NA. Must also work in the default production mode (S1b, S3) |
| `aux=exact table=FILE` | at the three `tnt_run2` sites in `hmc.c`, fill `samp_stats[0..N-1]` with iid draws from r(theta) over the 144 pairs (`gsl_ran_discrete`, freeing each table), in the same column order as TNT (edges, two-stars); `tnt_restore` becomes a no-op. The gradient and Z-ratio code read `samp_stats` unchanged |
| `ndg=exact table=FILE` | exact prior: log prior = p log a_C(theta), computed as a difference of two log-sum-exps; gradient = p (E_theta[g given interior] - E_theta[g]); ignores the pool. Use prior type `ndg` with warm-start file `none` |
| `hull=frozen hull_file=FILE` | build the hull once from FILE (warm-start format: a row count, then `s1 s2` rows); never add pool points; classify by the polygon test alone, bypassing the `seen[]` gate in `hull_is_interior` |
| `hull_dump_at=i1,i2,... hull_dump_prefix=PATH` | call `hull_dump` at those iterations (adaptive mode) |

Variant B's true hull is `hull=frozen` with a hull file listing all 144 pairs.

Tests (all must pass before any long run):
- R1 regression: build the unmodified binary from the current commit. With no new flags, the new binary's results (samples) file matches it byte for byte on 2 replicates each of production p=1 and p=10. Ignore the log and time files, which contain runtimes.
- T1 exact prior: value and gradient match R finite differences to 1e-8 at 5 thetas.
- T2 exact sampler: chi-square goodness of fit on 10^6 draws at 3 thetas.
- T3 frozen hull: classification of the 144 pairs matches R for the true hull and for 3 pilots.
- Smoke test: every config with 2 replicates x 3,000 iterations. Acceptance above 0.2 and below 0.999 (exact-prior variants at p = 10 legitimately reach 0.96 to 0.99). Variant A at N = 200 within 0.2 SD of the reference means for (7,14), and within 0.3 SD for (7,8) and (7,17), where the p = 1 large-step bias is bigger.

---

## 5. Scripts (`two-star-n7/benchmark/R/`)

| Script | Does |
|---|---|
| `00_table.R` | 144-pair table, hull checks, observed graph files |
| `01_reference.R` | S0 references, refinement check, acceptance-target check |
| `02_pilots.R` | 60 pilot hulls (3 sizes x 20), hull files, misclassification counts |
| `03_hull_exact.R` | S2 distortions and posterior predictive misclassified mass |
| `04_run.R` | config table for S1, S1b, S3, S4, S5; parallel `mclapply` over (config, replicate) with `detectCores() - 2` cores; resumable |
| `05_score.R` | exact diagnostics for new chains and the S5 re-scores |
| `06_outputs.R` | tables, figures, `RESULTS_SUMMARY.md` |

Reuse the binary call pattern (`setwd("./src")`, `system2("./hmc", ...)`) and the results-file reading from `05_run_hmc_replicates.R`, but not its per-row `EtaToMu` loop. Match its code style.

---

## 6. Outputs

Main text (replacing Table 1 and Figure 1; net two small additions):
- **Table A (accuracy)**: rows p x {A, B, C, D} at N in {10, 200}, plus production, plus the S1b rows. Columns: diagnostics 1 to 5 with between-replicate SD. Also write the full CSV for every config.
- **Table H (hull)**: rows m in {10^3, 10^4, 10^5}, plus the adaptive hull at the end of its run for (7,14) (S5) and for (7,8) and (7,17) (S3). Columns: misclassified states (median, range), posterior predictive misclassified mass, distortion at p=1 and p=10, and for m = 10^5 the sampling-error part from the decomposition.
- **Figure 1 (revised)**: mu-space contours at 50% and 80%. Rows p in {1, 10}; columns N = 10 and N = 200; reference in black, variant B in blue, variant D in red. Build every contour the same way: map draws to mu, `MASS::kde2d` on a shared grid and bandwidth, levels from density values at the draws. Use iid reference draws for the black contours.
- **Figure E (error versus N)**: rows p; columns standardized mu_e error, standardized mu_t error, E[a_C] error, P(e >= 20) error; x = N on a log scale; one line per variant with +/- 2 SE bars; production as a hollow marker at N = 10. In the p = 1 row, add S1b's variant A as a dashed line.

Supplement: robustness table (S3), TNT effort table (S4), refinement table (S0), full posterior summaries for every config with KL and its baseline, and the Gaussian and uniform control rows.

`RESULTS_SUMMARY.md`: one short paragraph with numbers for each memo section 7 question.
1. How much error does prior estimation add? (B vs A)
2. When does hull approximation materially change inference? (S2, C vs B)
3. Which errors respond to larger N or longer TNT, and which respond to step size instead? (Figure E, S4, S1b)
4. Which settings are accurate enough for the quantities of interest?

---

## 7. Expected patterns (independent prototype; use these to catch bugs)

A Python replica of the noisy HMC with exact draws (4 to 8 chains of 20,000 to 40,000 iterations per setting) and an exact re-score of the stored production chains give the following. The new C runs should land close to these.

| Setting | Acceptance | Std. error mu_e, mu_t | E[a_C] error | P(e>=20) error |
|---|---|---|---|---|
| A, p=1, eps 1.57, N=10 | 0.71 | +0.03, +0.07 | -0.004 | +0.0030 |
| A, p=1, eps 1.57, N=200 | 0.79 | +0.03, +0.05 | -0.004 | +0.0024 |
| A, p=1, eps 0.39 L 4, N=10 | 0.94 | +0.01, +0.01 | -0.000 | +0.0005 |
| A, p=1, eps 0.39 L 4, N=200 | 0.99 | 0.00, 0.00 | -0.000 | +0.0000 |
| A, p=10, N=10 or 200 | 0.96 to 0.99 | about 0 | about 0 | +0.0001 |
| B, p=10, N=10 | 0.66 | +0.00, +0.01 | -0.003 | +0.0003 |
| B, p=10, N=200 | 0.89 | about 0 | about 0 | about 0 |
| Production (stored), p=1 | 0.68 | +0.09, +0.15 | -0.009 | +0.0086 |
| Production (stored), p=10 | 0.67 | +0.01, +0.02 | -0.002 | +0.0005 |
| Production (stored), normal | 0.67 | +0.15, +0.20 | -0.006 | +0.0151 |

S3 at N = 10 (prototype; production mode used exact draws in place of TNT):

| Setting | Acceptance | Std. error mu_e, mu_t | E[a_C] error | P(e>=20) error |
|---|---|---|---|---|
| A, (7,8), p=1 | 0.96 | -0.03, -0.01 | +0.012 | not computed |
| A, (7,8), p=10 | 0.98 | +0.01, +0.02 | +0.003 | not computed |
| A, (7,17), p=1 | 0.55 | +0.10, +0.15 | -0.013 | not computed |
| A, (7,17), p=10 | 0.95 | 0.00, +0.01 | -0.000 | not computed |
| Production, (7,8), p=1 | 0.80 | -0.01, +0.03 | +0.029 | 0 |
| Production, (7,8), p=10 | 0.65 | 0.00, +0.01 | +0.001 | 0 |
| Production, (7,17), p=1 | 0.54 | +0.08, +0.12 | -0.011 | +0.0076 |
| Production, (7,17), p=10 | 0.63 | 0.00, +0.01 | -0.004 | +0.0009 |

- C should match its own pilot's exact target from S2. At p = 10 the prototype lands within 0.03 SD of it at N = 10 and 0.01 SD at N = 200. At p = 1 it sits about 0.1 SD above it (+0.08, +0.13 at N = 10), roughly twice A's large-step bias, because the incomplete hull also makes the prior estimate noisier. If C misses its own S2 target by more than 0.05 SD at p = 10, suspect the frozen-hull code.
- How far C sits from the reference depends on the pilot. S2 at m = 10^5 gives distortions from -0.1 to 2.3 SD at p = 10 (median about 0.7 for mu_e and 0.9 to 1.0 for mu_t, across two independent sets of 20 pilots) and at most 0.23 SD at p = 1.
- S2 at m = 10^5: 9 to 25 of 144 states misclassified (median about 18), carrying 0.17 to 0.48 posterior predictive probability. P(e >= 20) shifts +0.001 to +0.005 at p = 1 and +0.002 to +0.029 at p = 10 (references 0.0051 and 0.0017).
- Production at p = 10 matches prototype B closely, so TNT and the adaptive hull add little there. At p = 1, production is worse than prototype B at the same tuning (mu_t +0.15 against +0.08 SD), so D minus C is likely visible at p = 1 and small at p = 10.
- The S5 re-scores should reproduce the stored-production rows above to within about 0.005 SD (the check used every 5th draw).

---

## 8. Run order and budget

1. Sampler flags and tests R1, T1 to T3.
2. `00` to `03`. S0 and S2 need no MCMC, so the hull result is available before any long run.
3. Smoke test.
4. `04_run.R` overnight. Stored production chains take 10 to 75 seconds each (p <= 10), and exact-draw chains take a few seconds. Roughly 20 CPU-hours in total (S1 D about 5, S3 about 8, S4 about 7, the rest under 1), so 2 to 3 hours of wall time on 8 to 10 cores.
5. `05`, `06`.

New chains: 480 (S1) + 80 (S1b) + 320 (S3) + 40 (S4) + 40 (S5) = 960.

---

## 9. Notes for Mark's writing

- The existing Table 1 "PMSE" column is MSE_mu (memo Eq. 6), not predictive MSE: `05_run_hmc_replicates.R` computes var(mu) + (mean(mu) - g_obs)^2. The theta-grid gives MSE_mu = (5.167, 91.28) for ND p=10 against the paper's exact (5.187, 91.717). Predictive MSE is about twice MSE_mu, for example (12.94, 239.1) versus (6.15, 113.9) at p=1.
- The old claim that the non-degeneracy posterior is more robust to the approximation is confounded by step size. The stored chains used eps of about 1.6 to 1.8 for p = 1 and the normal prior but 0.27 for p = 10. S1b gives the comparison at matched tuning.
- A hull estimated near one observation can misrepresent the interior near another. The (7,14) pilots give an interior probability of 0.04 under the (7,8) posterior against a true 0.435, which is one reason the production sampler grows its hull adaptively.
- The credible-region diagnostic uses theta-space regions, while Figure 1 shows mu-space contours.
- The boundary of the convex support is one minimum-two-star state per edge count, which includes 2-regular graphs such as (7,7), not only empty and complete graphs.

---

## 10. Implementation notes (added 2026-12-01)

Sections 0 to 9 above are the plan as approved (v3), copied verbatim. This section records what was verified against the repository before any code was written, and the decisions taken where the plan was silent or slightly off.

### Verified against the repository

- The sampler at commit `062e61a` reproduces the stored ndg p=1 (reps 1-2), ndg p=10 (reps 1-2) and uniform (rep 1) chains in `results/posterior-20rep-*.RDS` bit for bit from their stored `c_seed` and `start_eta`. Two runs with the same inputs give byte-identical results and stdout. The S5 hull reruns are therefore exact replays.
- `make test` passes at baseline (28 C assertions, 6 R cross-checks).
- Section 1's table facts hold: 144 pairs, sum f = 2^21, the listed hull vertices, 122 interior and 22 boundary states (one minimum-t state per edge count), f = 3,990 / 10,500 / 105 for (7,14) / (7,8) / (7,17), and `data/inhull.RDS` is the 2101 x 2101 grid.

### Findings that affect later sections

1. The stored normal-prior chains were sampled under N(0, 10 I), not N(0, 100 I): only the binary from before commit `75d4a68` ("Correction for g7") reproduces `posterior-20rep-normal.RDS`. Scoring them against an N(0, 100 I) reference mixes approximation error with a prior mismatch (Section 7's +0.15, +0.20 SD production-normal row is affected). Default for S5, to confirm when we get there: rerun the 20 normal chains with the current binary, and optionally add a variance-10 S0 reference to score the stored chains.
2. The p = 10 tuning eps = 0.27 is the mean of the stored chains' final eps (0.269); the median is 0.258. L = 6 either way. Decision: keep eps = 0.27, L = 6 so the Section 7 prototype numbers still apply.
3. The stored chains used different start spreads: Sigma = M^-1 for normal and uniform, M^-1 / 2 for ndg p=1, M^-1 / 4 for ndg p=10 (what `05_run_hmc_replicates.R` does now). S5 uses the stored `start_eta`, so nothing breaks.
4. T1 to T3 need the 144-pair table, so `00_table.R` runs before them. The pilot half of T3 runs once `02_pilots.R` exists, before the smoke test.
5. The top-level `.gitignore` rule `*/chains/*` does not match `two-star-n7/benchmark/chains/`; add a rule with `04_run.R`.
6. Behavior inherited by variants B to D from production: if the fresh draws at the current point contain no interior state, log p(theta_cur) = -inf and the move is accepted automatically, unless the proposed point's draws contain none either (then it is rejected).

### Section 4 as implemented

- `src/oracle.c` / `oracle.h` (new, benchmark only): loads `benchmark/data/g7_table.txt` (header `e t f interior`) and draws iid statistics from r(theta) with `gsl_ran_discrete`, one table per call, freed after.
- `src/prior.c` / `prior.h`: new type `PRIOR_NDG_EXACT` (p log a_C(theta) as a difference of two log-sum-exps with separate shifts; gradient p (E[g | interior] - E[g]); the pool is ignored). Frozen-hull switch: pool samples are not added to the hull and are classified by the polygon test alone. The exact-prior math lives in `prior.c` (no GSL), so the `test_prior` link line is unchanged.
- `src/hull.c` / `hull.h`: new `hull_is_interior_geom` (polygon test without the `seen[]` gate); existing functions unchanged.
- `src/hmc.c` / `hmc.h`: one new `HMC_OPTS` argument. The TNT run/restore pairs go through helpers that are pass-throughs unless `aux=exact`. With fixed eps/L both tuning blocks are skipped and the `1000 eps: ... nfrogs: ...` stdout line is still printed at i = 1000. Hull dumps are written after iteration i completes, to `<prefix><i>.txt`. The log gets an `options:` line only when flags are passed.
- `src/hmc_driver.c`: accepts `nargs >= 19`; flags are strict `key=value`.
  - `ndraws=N`, `burnin=B` (whole numbers >= 1; defaults 10 and 500)
  - `eps=E L=K` (together or not at all)
  - `aux=tnt|exact`, `ndg=is|exact`, `table=FILE` (needed by either exact mode)
  - `hull=adaptive|frozen`, `hull_file=FILE`
  - `hull_dump_at=i1,i2,...`, `hull_dump_prefix=PATH`
- Validation, each a fatal error: unknown or duplicate flag, malformed number; `ndg=exact` or `hull=frozen` without prior type `ndg` and warm-start file `none`; `ndg=exact` with `hull=frozen` or hull dumps; ndg/hull flags with a non-ndg prior; any flag that would be silently ignored (`table` without an exact mode, `hull_file` without `hull=frozen`, a dump prefix without a dump list or the reverse, `burnin` with `aux=exact`). The table must have sum f = 2^(number of dyads), statistics inside the bounding box, at least one interior state, and an `interior` column equal to the C hull of its own points. A dump iteration past the end of the run only warns.
- Tests: R1 as specified, plus byte-identical stdout, log identical apart from the results-path and time lines, one normal and one uniform replicate, every flag set explicitly to its default (R1b), and the S5 dump schedule (R1c). T0 = `make test`. T4 (added) checks flag plumbing and that each bad flag stops the run.
