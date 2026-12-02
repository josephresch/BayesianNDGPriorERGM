# test_R1_regression.R
# -----------------------------------------------------------------------
# Test R1 (benchmark/PLAN.md, section 4): with no new flags, the modified
# sampler must reproduce the unmodified one byte for byte.
#
#   baseline   src/ at base_commit, built from `git archive` in a temp dir
#   new        src/ in the working tree (make all)
#
# Every case is a full 100,000-iteration chain started from a stored
# replicate's c_seed and start_eta (results/posterior-20rep-*.RDS), with
# the arguments 05_run_hmc_replicates.R passes.
#
#   R1   ndg p=1 reps 1-2 and ndg p=10 reps 1-2 (the plan's test), plus
#        normal rep 1 and uniform rep 1, run with both binaries. Results
#        files byte-identical; stdout and stderr byte-identical; log
#        identical apart from its results_file and time_(seconds) lines.
#   R1b  ndg p=1 rep 1, new binary, every flag set to its default value.
#        Results byte-identical to the baseline's.
#   R1c  ndg p=1 rep 1 and ndg p=10 rep 2, new binary, with the S5 hull
#        dump schedule. Results byte-identical to the baseline's, all six
#        dumps written, and the hull never shrinks between dumps.
#
# Also reported, not pass/fail: whether each new chain's retained draws
# equal the stored samples_eta. Expected for ndg and uniform; not for
# normal, whose stored chains used N(0, 10 I) (PLAN.md, section 10).
#
# Run from two-star-n7/:   Rscript benchmark/tests/test_R1_regression.R
# Exits with status 1 if any check fails. Outputs go to a temp directory.
# -----------------------------------------------------------------------

options(scipen = 999)

if (!file.exists("src/hmc_driver.c") || !dir.exists("benchmark")) {
	stop("Run from two-star-n7/:  Rscript benchmark/tests/test_R1_regression.R")
}

base_commit  = "062e61a"     # last commit before the benchmark flags
chain_length = 100000
warmup       = 1000
dump_iters   = c(0, 10, 100, 1000, 10000, 99999)
n_cores      = max(1L, parallel::detectCores() - 2L)

work = tempfile("R1_")
dir.create(work)
cat(sprintf("R1 regression | baseline %s | %d cores | work dir %s\n",
            base_commit, n_cores, work))

# -----------------------------------------------------------------------
#   BUILD both binaries
# -----------------------------------------------------------------------
build = function(src_dir, tag) {
	log = file.path(work, sprintf("make_%s.txt", tag))
	rc  = system2("make", c("-C", src_dir, "all"), stdout = log, stderr = log)
	if (rc != 0) stop(sprintf("make failed for %s; see %s", tag, log))
	n_warn = length(grep("warning", readLines(log), ignore.case = TRUE))
	cat(sprintf("  built %-8s (%d compiler warnings)\n", tag, n_warn))
	normalizePath(file.path(src_dir, "hmc"))
}

repo_root = system2("git", c("rev-parse", "--show-toplevel"), stdout = TRUE)
tarball   = file.path(work, "baseline.tar")
if (system2("git", c("-C", repo_root, "archive", "-o", tarball, base_commit, "two-star-n7/src")) != 0) {
	stop("git archive failed")
}
untar(tarball, exdir = file.path(work, "baseline"))

bins = c(base = build(file.path(work, "baseline", "two-star-n7", "src"), "baseline"),
         new  = build("src", "new"))

# -----------------------------------------------------------------------
#   CASES and JOBS
# -----------------------------------------------------------------------
cases = data.frame(
	id     = c("p1_r1", "p1_r2", "p10_r1", "p10_r2", "normal_r1", "uniform_r1",
	           "p1_r1_defaults", "p1_r1_dumps", "p10_r2_dumps"),
	test   = c("R1", "R1", "R1", "R1", "R1", "R1", "R1b", "R1c", "R1c"),
	stored = c("ndg-p1", "ndg-p1", "ndg-p10", "ndg-p10", "normal", "uniform",
	           "ndg-p1", "ndg-p1", "ndg-p10"),
	rep    = c(1, 2, 1, 2, 1, 1, 1, 1, 2),
	stringsAsFactors = FALSE)

# R1 cases run with both binaries; R1b and R1c only with the new one and
# are compared with the R1 baseline run of the same replicate.
jobs = rbind(
	data.frame(id = cases$id[cases$test == "R1"], bin = "base", stringsAsFactors = FALSE),
	data.frame(id = cases$id, bin = "new", stringsAsFactors = FALSE))

stored = list()
for (nm in unique(cases$stored)) {
	stored[[nm]] = readRDS(sprintf("results/posterior-20rep-%s.RDS", nm))
}

flags_for = function(cs, out_dir) {
	if (cs$test == "R1b") {
		return(c("ndraws=10", "burnin=500", "aux=tnt", "ndg=is", "hull=adaptive"))
	}
	if (cs$test == "R1c") {
		return(c(paste0("hull_dump_at=", paste(dump_iters, collapse = ",")),
		         paste0("hull_dump_prefix=", file.path(out_dir, "hull_"))))
	}
	character(0)
}

# Same argument vector as 05_run_hmc_replicates.R (theta via the implicit
# as.character in c(), 15 significant digits), with absolute data paths.
make_args = function(cs, out_dir) {
	r     = stored[[cs$stored]][[cs$rep]]
	ptype = if (startsWith(cs$stored, "ndg")) "ndg" else cs$stored
	p     = if (cs$stored == "ndg-p10") 10 else 1
	c(normalizePath("data/g7.txt"), "es",
	  r$start_eta[1], r$start_eta[2],
	  "tnt", 0.5, 100, "bri",
	  ptype, normalizePath("data/ndg_prior.txt"), p,
	  formatC(r$c_seed, format = "d"),
	  file.path(out_dir, "results.txt"), file.path(out_dir, "log.txt"), file.path(out_dir, "time.txt"),
	  0.651, formatC(chain_length, format = "d"), "yes",
	  flags_for(cs, out_dir))
}

out_dir_of = function(id, bin) file.path(work, id, bin)

run_job = function(j) {
	jb = jobs[j, ]
	cs = cases[cases$id == jb$id, ]
	od = out_dir_of(jb$id, jb$bin)
	dir.create(od, recursive = TRUE, showWarnings = FALSE)
	t0 = proc.time()[["elapsed"]]
	rc = system2(bins[[jb$bin]], make_args(cs, od),
	             stdout = file.path(od, "stdout.txt"), stderr = file.path(od, "stderr.txt"))
	list(rc = rc, sec = proc.time()[["elapsed"]] - t0)
}

cat(sprintf("Running %d chains of %d iterations...\n", nrow(jobs), chain_length))
t_all = proc.time()[["elapsed"]]
res   = parallel::mclapply(seq_len(nrow(jobs)), run_job, mc.cores = n_cores, mc.preschedule = FALSE)
cat(sprintf("  done in %.0f s\n", proc.time()[["elapsed"]] - t_all))

# -----------------------------------------------------------------------
#   CHECKS
# -----------------------------------------------------------------------
checks = data.frame(test = character(0), case = character(0), check = character(0),
                    pass = logical(0), stringsAsFactors = FALSE)
rec = function(test, case, check, pass) {
	checks[nrow(checks) + 1, ] <<- list(test, case, check, isTRUE(pass))
}

md5      = function(path) unname(tools::md5sum(path))
same     = function(a, b) file.exists(a) && file.exists(b) && md5(a) == md5(b)
log_core = function(path) {
	x = readLines(path)
	x[!grepl("^(results_file|time_\\(seconds\\)):", x)]
}
dump_observed = function(path) {
	h = readLines(path, n = 1)
	as.numeric(sub("^# hull dump: ([0-9]+) observed.*$", "\\1", h))
}

for (j in seq_len(nrow(jobs))) {
	jb = jobs[j, ]
	rec(cases$test[cases$id == jb$id], jb$id, sprintf("%s binary exits 0", jb$bin), res[[j]]$rc == 0)
}

for (k in seq_len(nrow(cases))) {
	cs   = cases[k, ]
	new  = out_dir_of(cs$id, "new")
	base = out_dir_of(if (cs$test == "R1") cs$id else
	                  cases$id[cases$test == "R1" & cases$stored == cs$stored & cases$rep == cs$rep],
	                  "base")

	rec(cs$test, cs$id, "results identical to baseline",
	    same(file.path(new, "results.txt"), file.path(base, "results.txt")))

	if (cs$test == "R1") {
		rec(cs$test, cs$id, "stdout identical", same(file.path(new, "stdout.txt"), file.path(base, "stdout.txt")))
		rec(cs$test, cs$id, "stderr identical", same(file.path(new, "stderr.txt"), file.path(base, "stderr.txt")))
		rec(cs$test, cs$id, "log identical (path and time lines excluded)",
		    identical(log_core(file.path(new, "log.txt")), log_core(file.path(base, "log.txt"))))
	}
	if (cs$test == "R1b") {
		rec(cs$test, cs$id, "log records the options",
		    any(grepl("^options: ndraws=10 burnin=500 aux=tnt ndg=is hull=adaptive$", readLines(file.path(new, "log.txt")))))
	}
	if (cs$test == "R1c") {
		dumps = file.path(new, sprintf("hull_%d.txt", dump_iters))
		rec(cs$test, cs$id, "all six hull dumps written", all(file.exists(dumps)))
		if (all(file.exists(dumps))) {
			obs = sapply(dumps, dump_observed)
			rec(cs$test, cs$id, sprintf("hull never shrinks (observed points %s)", paste(obs, collapse = " ")),
			    all(diff(obs) >= 0) && obs[1] >= 100)
		}
	}
}

# Informational: retained draws vs the stored samples_eta
info = character(0)
for (k in which(cases$test == "R1")) {
	cs = cases[k, ]
	x  = as.matrix(read.table(file.path(out_dir_of(cs$id, "new"), "results.txt"), header = TRUE))
	x  = x[(warmup + 1L):nrow(x), , drop = FALSE]
	y  = stored[[cs$stored]][[cs$rep]]$samples_eta
	info = c(info, sprintf("  %-12s retained draws identical to stored %s rep %d: %s",
	                       cs$id, cs$stored, cs$rep, identical(unname(x), unname(y))))
}

# -----------------------------------------------------------------------
#   REPORT
# -----------------------------------------------------------------------
cat("\n=== R1 checks ===\n")
for (k in seq_len(nrow(checks))) {
	cat(sprintf("  [%s] %-4s %-15s %s\n", if (checks$pass[k]) "PASS" else "FAIL",
	            checks$test[k], checks$case[k], checks$check[k]))
}
cat("\nStored-chain replay (information only; normal is expected to differ):\n")
cat(info, sep = "\n")
cat(sprintf("\nChain run times (s): %s\n",
            paste(sprintf("%s/%s %.0f", jobs$id, jobs$bin, sapply(res, `[[`, "sec")), collapse = ", ")))

n_fail = sum(!checks$pass)
cat(sprintf("\n=== R1 summary: %d passed, %d failed ===\n", sum(checks$pass), n_fail))
if (n_fail > 0) quit(save = "no", status = 1)
