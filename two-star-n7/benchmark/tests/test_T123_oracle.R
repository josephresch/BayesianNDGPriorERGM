# test_T123_oracle.R
# -----------------------------------------------------------------------
# Tests T1-T3 (benchmark/PLAN.md, section 4): the sampler's benchmark
# oracle code, run through src/test_bench, against independent R
# computations.
#
#   T1  exact prior (ndg=exact): log p and its gradient at 5 thetas,
#       p = 1 and 10. Value vs R enumeration, gradient vs numDeriv finite
#       differences, both to 1e-8 relative to max(1, |R value|); also vs
#       R's closed-form gradient. The IS pool must be ignored.
#   T2  exact sampler (aux=exact): chi-square goodness of fit of 10^6
#       draws at each of 3 thetas (cells with expected count < 5 pooled),
#       p-value > 0.001; every draw is a table state; the same seed gives
#       the same draws.
#   T3  frozen hull (hull=frozen): the classification of the 144 states
#       matches an independent R hull test (grDevices::chull) for the true
#       hull, which must also reproduce the table's interior column, and
#       for pilot hulls C_1..C_3 once 02_pilots.R has written them. The
#       frozen hull must not grow.
#   Also: the sampler's graph reader sees (e, t) = (7,14), (7,8), (7,17)
#   in the three observed-graph files.
#
# Needs benchmark/data/ from benchmark/R/00_table.R.
# Run from two-star-n7/:   Rscript benchmark/tests/test_T123_oracle.R
# Exits with status 1 if any check fails.
# -----------------------------------------------------------------------

suppressPackageStartupMessages(library(numDeriv))

if (!file.exists("src/test_bench.c") || !file.exists("benchmark/data/g7_table.txt")) {
	stop("Run from two-star-n7/ after benchmark/R/00_table.R:  Rscript benchmark/tests/test_T123_oracle.R")
}

tol_rel     = 1e-8
p_min       = 0.001
n_draws     = 1e6
table_file  = "benchmark/data/g7_table.txt"
hull_true   = "benchmark/data/hull_true.txt"
pilot_files = sprintf("benchmark/data/pilots/pilot_m100000_r%02d.txt", 1:3)
graph_files = c("data/g7.txt", "benchmark/data/g7_obs_7_8.txt", "benchmark/data/g7_obs_7_17.txt")
graph_want  = rbind(c(7, 14), c(7, 8), c(7, 17))

n_pass = 0L
n_fail = 0L
rec = function(tag, ok) {
	if (isTRUE(ok)) { n_pass <<- n_pass + 1L; cat(sprintf("  [PASS] %s\n", tag)) }
	else            { n_fail <<- n_fail + 1L; cat(sprintf("  [FAIL] %s\n", tag)) }
}

# -----------------------------------------------------------------------
#   BUILD and RUN the C harness
# -----------------------------------------------------------------------
make_log = tempfile("make_", fileext = ".txt")
if (system2("make", c("-C", "src", "test_bench"), stdout = make_log, stderr = make_log) != 0) {
	stop(sprintf("make test_bench failed; see %s", make_log))
}

have_pilots = all(file.exists(pilot_files))
hull_files  = c(hull_true, if (have_pilots) pilot_files)
dump_file   = tempfile("test_bench_", fileext = ".txt")
args = c(paste0("table=", table_file), paste0("out=", dump_file),
         paste0("hull=", hull_files), paste0("graph=", graph_files))
if (system2("src/test_bench", args, stdout = FALSE) != 0) stop("src/test_bench failed")

dump  = strsplit(readLines(dump_file), " ")
field = function(tag) {
	rows = dump[vapply(dump, `[`, "", 1) == tag]
	if (length(rows) == 0) return(matrix(numeric(0), 0, 0))
	do.call(rbind, lapply(rows, function(r) as.numeric(r[-1])))
}

# -----------------------------------------------------------------------
#   R REFERENCE (enumeration over the table)
# -----------------------------------------------------------------------
tab = read.table(table_file, header = TRUE)
int = tab$interior == 1

lse    = function(z) { m = max(z); m + log(sum(exp(z - m))) }
z_of   = function(th) log(tab$f) + th[1] * tab$e + th[2] * tab$t
log_ac = function(th) { z = z_of(th); lse(z[int]) - lse(z) }
grad_closed = function(th) {
	z = z_of(th)
	w = exp(z - max(z))
	v = exp(z[int] - max(z[int]))
	c(sum(v * tab$e[int]) / sum(v) - sum(w * tab$e) / sum(w),
	  sum(v * tab$t[int]) / sum(v) - sum(w * tab$t) / sum(w))
}
rel = function(got, want) max(abs(got - want) / pmax(1, abs(want)))

# -----------------------------------------------------------------------
#   T1: exact prior
# -----------------------------------------------------------------------
cat("\n=== T1: exact prior (ndg=exact) vs R enumeration and numDeriv ===\n")
t1 = field("T1")
for (i in seq_len(nrow(t1))) {
	p  = t1[i, 1]; th = t1[i, 2:3]; lp = t1[i, 4]; g = t1[i, 5:6]
	f  = function(x) p * log_ac(x)
	fd = numDeriv::grad(f, th)
	cf = p * grad_closed(th)
	tag = sprintf("p=%-2g theta=(%+.4f, %+.4f) a_C=%.3e", p, th[1], th[2], exp(lp / p))
	rec(sprintf("%s  value   rel err %.1e", tag, rel(lp, f(th))), rel(lp, f(th)) <= tol_rel)
	rec(sprintf("%s  grad FD rel err %.1e", tag, rel(g, fd)),    rel(g, fd) <= tol_rel)
	rec(sprintf("%s  grad CF rel err %.1e", tag, rel(g, cf)),    rel(g, cf) <= tol_rel)
}
t1p = field("T1POOL")
for (i in seq_len(nrow(t1p))) rec(sprintf("p=%g exact prior ignores the IS pool", t1p[i, 1]), t1p[i, 2] == 1)
rec("T1 covered 5 thetas x 2 strengths", nrow(t1) == 10)

# -----------------------------------------------------------------------
#   T2: exact sampler
# -----------------------------------------------------------------------
cat("\n=== T2: exact sampler (aux=exact), chi-square on 10^6 draws ===\n")
t2 = field("T2")
for (j in sort(unique(t2[, 1]))) {
	rows = t2[t2[, 1] == j, , drop = FALSE]
	th   = rows[1, 2:3]
	obs  = rows[order(rows[, 4]), 5]
	z    = z_of(th)
	expd = n_draws * exp(z - lse(z))
	big  = expd >= 5
	O    = c(obs[big], sum(obs[!big]))
	E    = c(expd[big], sum(expd[!big]))
	keep = E > 0
	x2   = sum((O[keep] - E[keep])^2 / E[keep])
	df   = sum(keep) - 1
	pv   = pchisq(x2, df, lower.tail = FALSE)
	rec(sprintf("theta=(%+.4f, %+.4f): %d draws, X2=%.1f on %d df, p=%.3f",
	            th[1], th[2], sum(obs), x2, df, pv), sum(obs) == n_draws && pv > p_min)
}
t2b = field("T2BAD")
rec("every draw is a table state", nrow(t2b) == 3 && all(t2b[, 2] == 0))
rec("same seed gives the same draws", field("T2REP")[1, 1] == 1)

# -----------------------------------------------------------------------
#   T3: frozen hull
# -----------------------------------------------------------------------
cat("\n=== T3: frozen hull (hull=frozen) vs R chull ===\n")

# independent of the C code and of 00_table.R: grDevices::chull, then the
# strict test (cross product > 0 for every directed edge of the CCW polygon)
r_classify = function(points) {
	V = points[rev(chull(points)), , drop = FALSE]   # chull is clockwise
	k = nrow(V)
	apply(as.matrix(tab[, c("e", "t")]), 1, function(q) {
		all(vapply(seq_len(k), function(i) {
			j = if (i == k) 1 else i + 1
			(V[j, 1] - V[i, 1]) * (q[2] - V[i, 2]) - (V[j, 2] - V[i, 2]) * (q[1] - V[i, 1]) > 0
		}, logical(1)))
	})
}
read_hull_file = function(path) {
	x = read.table(path, skip = 1)
	stopifnot(nrow(x) == scan(path, n = 1, quiet = TRUE))
	as.matrix(x[, 1:2])
}

t3 = field("T3"); t3g = field("T3GROW"); t3f = field("T3FAIL")
rec("every hull file could be frozen", nrow(t3f) == 0)
for (h in seq_along(hull_files)) {
	rows = t3[t3[, 1] == h - 1, , drop = FALSE]
	rows = rows[order(rows[, 2]), , drop = FALSE]
	c_int = rows[, 5] == 1
	r_int = r_classify(read_hull_file(hull_files[h]))
	nm = basename(hull_files[h])
	rec(sprintf("%-26s C and R agree on all 144 states (%d interior)", nm, sum(r_int)),
	    nrow(rows) == nrow(tab) && identical(c_int, unname(r_int)))
	if (h == 1) rec("true hull reproduces the table's interior column (122/22)",
	                identical(c_int, int) && sum(c_int) == 122)
	g = t3g[t3g[, 1] == h - 1, , drop = FALSE]
	rec(sprintf("%-26s frozen hull did not grow (%g -> %g points)", nm, g[1, 2], g[1, 3]),
	    nrow(g) == 1 && g[1, 2] == g[1, 3])
}
if (!have_pilots) {
	cat(sprintf("  [SKIP] pilot hulls C_1..C_3: %s not written yet (02_pilots.R)\n", dirname(pilot_files[1])))
}

# -----------------------------------------------------------------------
#   Observed graphs as the sampler reads them
# -----------------------------------------------------------------------
cat("\n=== Observed graphs (C reader) ===\n")
gr = field("GRAPH")
for (g in seq_along(graph_files)) {
	r = gr[gr[, 1] == g - 1, , drop = FALSE]
	rec(sprintf("%-32s nnodes=%g e=%g t=%g", graph_files[g], r[1, 2], r[1, 3], r[1, 4]),
	    nrow(r) == 1 && r[1, 2] == 7 && r[1, 3] == graph_want[g, 1] && r[1, 4] == graph_want[g, 2])
}

cat(sprintf("\n=== T1-T3 summary: %d passed, %d failed%s ===\n", n_pass, n_fail,
            if (have_pilots) "" else " (pilot part of T3 pending)"))
if (n_fail > 0) quit(save = "no", status = 1)
