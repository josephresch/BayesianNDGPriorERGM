# test_T4_flags.R
# -----------------------------------------------------------------------
# Test T4 (benchmark/PLAN.md, section 10): the hmc binary's benchmark flags
# reach the sampler, and bad flags stop the run before it starts.
#
# Short runs that must work:
#   F1  ndg=exact aux=exact, eps=0.39 L=4, ndraws=50, 1,100 iterations:
#       every stepsize line shows eps 0.39 and L 4; the "1000 eps:" line
#       parses with 05_run_hmc_replicates.R's regex to (0.39, 4); no
#       dual-averaging lines; the log reports ndraws and the options.
#   F2  hull=frozen (true hull), TNT, burnin=700, ndraws=20, dumps after
#       iterations 0, 5, 99 of 100: the log reports burnin and ndraws, the
#       three dumps are identical (144 points, 10 vertices), and dual
#       averaging still runs because eps and L were not given.
#   F3  production prior (warm start), dumps after 0, 50, 500 of 51
#       iterations: 0 and 50 written, 500 skipped with a warning, and the
#       hull never shrinks.
#   F4  normal prior with eps=0.39 L=4 (the S1b Gaussian control).
#   F5  observed graphs (7,8) and (7,17) with ndg=exact aux=exact.
#
# Bad flags: each run must exit nonzero, print the expected ERROR message
# and write no results file.
#
# Needs src/hmc (make all) and benchmark/data/ (benchmark/R/00_table.R).
# Run from two-star-n7/:   Rscript benchmark/tests/test_T4_flags.R
# Exits with status 1 if any check fails.
# -----------------------------------------------------------------------

options(scipen = 999)

if (!file.exists("src/hmc") || !file.exists("benchmark/data/g7_table.txt")) {
	stop("Run from two-star-n7/ after make all and 00_table.R:  Rscript benchmark/tests/test_T4_flags.R")
}

work      = tempfile("T4_")
dir.create(work)
bin       = normalizePath("src/hmc")
table     = normalizePath("benchmark/data/g7_table.txt")
hull_true = normalizePath("benchmark/data/hull_true.txt")
warm      = normalizePath("data/ndg_prior.txt")
map       = c(-2.4783349784476716, 0.4694443750091412)

n_pass = 0L
n_fail = 0L
rec = function(tag, ok) {
	if (isTRUE(ok)) { n_pass <<- n_pass + 1L; cat(sprintf("  [PASS] %s\n", tag)) }
	else            { n_fail <<- n_fail + 1L; cat(sprintf("  [FAIL] %s\n", tag)) }
}

run_hmc = function(tag, flags = character(0), iters = 100, prior = "ndg", ndg_file = "none",
                   data = "data/g7.txt") {
	od = file.path(work, gsub("[^A-Za-z0-9]+", "_", tag))
	dir.create(od)
	args = c(normalizePath(data), "es", map[1], map[2], "tnt", 0.5, 100, "bri",
	         prior, ndg_file, 1, 12345,
	         file.path(od, "results.txt"), file.path(od, "log.txt"), file.path(od, "time.txt"),
	         0.651, formatC(iters, format = "d"), "yes", flags)
	rc = system2(bin, args, stdout = file.path(od, "stdout.txt"), stderr = file.path(od, "stderr.txt"),
	             timeout = 120)
	rd = function(f) if (file.exists(file.path(od, f))) readLines(file.path(od, f)) else character(0)
	list(rc = rc, dir = od, stdout = rd("stdout.txt"), stderr = rd("stderr.txt"), log = rd("log.txt"),
	     results = file.path(od, "results.txt"))
}

# parse_stdout()'s regex for the final tuning line, from 05_run_hmc_replicates.R
parse_1000 = function(lines) {
	final_line = grep("^1000 eps:", lines, value = TRUE)
	if (length(final_line) != 1L) return(c(NA, NA))
	m = regmatches(final_line, regexec("^1000 eps: ([0-9.eE+-]+) epsbar: [0-9.eE+-]+ nfrogs: ([0-9]+)", final_line))[[1]]
	c(as.numeric(m[2]), as.integer(m[3]))
}
n_rows      = function(path) nrow(read.table(path, header = TRUE))
dump_header = function(path) readLines(path, n = 1)
dump_obs    = function(path) as.numeric(sub("^# hull dump: ([0-9]+) observed.*$", "\\1", dump_header(path)))
acceptance  = function(log) as.numeric(sub("^accepted: .*\\(([0-9.]+) %\\)$", "\\1", grep("^accepted:", log, value = TRUE))) / 100

# -----------------------------------------------------------------------
#   RUNS THAT MUST WORK
# -----------------------------------------------------------------------
cat("\n=== T4: flags reach the sampler ===\n")

r = run_hmc("F1", c("ndg=exact", "aux=exact", paste0("table=", table), "ndraws=50", "eps=0.39", "L=4"), iters = 1100)
rec("F1 exits 0", r$rc == 0)
step = grep("^stepsize", r$stdout, value = TRUE)
rec(sprintf("F1 all %d stepsize lines show eps 0.39, L 4", length(step)),
    length(step) == 11 && all(step == "stepsize 0.390000000000000 halfstepsize 0.195000000000000 L 4"))
rec("F1 the 1000 eps: line parses to (0.39, 4)", isTRUE(all.equal(parse_1000(r$stdout), c(0.39, 4))))
rec("F1 no dual-averaging lines", length(grep("^[0-9]+ eps:", r$stdout)) == 1)
rec("F1 log reports grad_ndraws: 50", "grad_ndraws: 50" %in% r$log)
rec("F1 log records the options", any(startsWith(r$log, "options: ndg=exact aux=exact table=")))
rec("F1 exact prior and table loaded",
    any(grepl("^Prior: NDG exact \\(p=1\\)", r$stdout)) && any(grepl("^Oracle table: 144 states from ", r$stdout)))
rec("F1 1,100 rows written", n_rows(r$results) == 1100)
acc = acceptance(r$log)
rec(sprintf("F1 acceptance %.3f in (0.2, 0.999)", acc), acc > 0.2 && acc < 0.999)

r = run_hmc("F2", c("hull=frozen", paste0("hull_file=", hull_true), "burnin=700", "ndraws=20",
                    "hull_dump_at=0,5,99", paste0("hull_dump_prefix=", file.path(work, "F2_hull_"))))
rec("F2 exits 0", r$rc == 0)
rec("F2 log reports grad_burnin: 700 and grad_ndraws: 20", all(c("grad_burnin: 700", "grad_ndraws: 20") %in% r$log))
rec("F2 hull frozen with 144 points and 10 vertices", "NDG hull frozen: 144 points, 10 vertices" %in% r$stdout)
dumps = file.path(work, sprintf("F2_hull_%d.txt", c(0, 5, 99)))
rec("F2 dumps after iterations 0, 5, 99 written", all(file.exists(dumps)))
if (all(file.exists(dumps))) {
	rec("F2 frozen dumps identical, 144 observed and 10 vertices",
	    length(unique(tools::md5sum(dumps))) == 1 &&
	    dump_header(dumps[1]) == "# hull dump: 144 observed, 10 vertices, bbox=[0,21]x[0,105]")
}
rec("F2 dual averaging runs without eps/L (100 tuning lines)", length(grep("^[0-9]+ eps:", r$stdout)) == 100)

r = run_hmc("F3", c("hull_dump_at=0,50,500", paste0("hull_dump_prefix=", file.path(work, "F3_hull_"))),
            iters = 51, ndg_file = warm)
rec("F3 exits 0", r$rc == 0)
rec("F3 warns that iteration 500 will not be dumped",
    any(grepl("^WARNING: hull_dump_at iteration 500 is past the last iteration \\(50\\)", r$stderr)))
d3 = file.path(work, sprintf("F3_hull_%d.txt", c(0, 50, 500)))
rec("F3 dumps 0 and 50 written, 500 not", all(file.exists(d3[1:2])) && !file.exists(d3[3]))
if (all(file.exists(d3[1:2]))) {
	o3 = sapply(d3[1:2], dump_obs)
	rec(sprintf("F3 hull never shrinks (%g -> %g observed)", o3[1], o3[2]), o3[1] >= 100 && o3[2] >= o3[1])
}

r = run_hmc("F4", c("eps=0.39", "L=4"), iters = 1100, prior = "normal")
rec("F4 normal prior with fixed eps/L exits 0", r$rc == 0)
rec("F4 normal prior is N(0, diag(100))", "Prior: Normal(0, diag(100))" %in% r$stdout)
rec("F4 the 1000 eps: line parses to (0.39, 4)", isTRUE(all.equal(parse_1000(r$stdout), c(0.39, 4))))

for (g in c("benchmark/data/g7_obs_7_8.txt", "benchmark/data/g7_obs_7_17.txt")) {
	r = run_hmc(paste0("F5 ", basename(g)), c("ndg=exact", "aux=exact", paste0("table=", table), "eps=1.57", "L=1"),
	            iters = 200, data = g)
	rec(sprintf("F5 %s exits 0 with 200 rows", basename(g)), r$rc == 0 && n_rows(r$results) == 200)
}

# -----------------------------------------------------------------------
#   BAD FLAGS
# -----------------------------------------------------------------------
cat("\n=== T4: bad flags stop the run ===\n")

bad_header = file.path(work, "bad_header.txt")
bad_flag   = file.path(work, "bad_interior.txt")
bad_sum    = file.path(work, "bad_sum.txt")
bad_hull   = file.path(work, "bad_hull.txt")
tab_lines  = readLines(table)
writeLines(c("e t freq interior", tab_lines[-1]), bad_header)
writeLines(sub("^7 14 3990 1$", "7 14 3990 0", tab_lines), bad_flag)
writeLines(tab_lines[tab_lines != "7 14 3990 1"], bad_sum)
writeLines(c("2", "0 0", "21 105"), bad_hull)
stopifnot(sum(tab_lines == "7 14 3990 1") == 1)

tbl = paste0("table=", table)
hf  = paste0("hull_file=", hull_true)
bad = list(
	list("unknown key",                       c("foo=1"),                                   "unknown option"),
	list("argument without =",                c("ndraws"),                                  "must be key=value"),
	list("empty key",                         c("=5"),                                      "must be key=value"),
	list("empty value",                       c("ndraws="),                                 "must be key=value"),
	list("key given twice",                   c("ndraws=10", "ndraws=20"),                  "given more than once"),
	list("ndraws=0",                          c("ndraws=0"),                                "must be a whole number"),
	list("ndraws=1e3",                        c("ndraws=1e3"),                              "must be a whole number"),
	list("ndraws=-5",                         c("ndraws=-5"),                               "must be a whole number"),
	list("burnin=abc",                        c("burnin=abc"),                              "must be a whole number"),
	list("eps without L",                     c("eps=0.3"),                                 "must be given together"),
	list("L without eps",                     c("L=3"),                                     "must be given together"),
	list("eps=-1",                            c("eps=-1", "L=2"),                           "must be a positive number"),
	list("eps=inf",                           c("eps=inf", "L=2"),                          "must be a positive number"),
	list("L=0",                               c("eps=0.1", "L=0"),                          "must be a whole number"),
	list("aux=bogus",                         c("aux=bogus"),                               "aux must be"),
	list("ndg=bogus",                         c("ndg=bogus"),                               "ndg must be"),
	list("hull=bogus",                        c("hull=bogus"),                              "hull must be"),
	list("aux=exact without table",           c("aux=exact"),                               "need table=FILE"),
	list("table without an exact mode",       c(tbl),                                       "table is only used"),
	list("burnin with aux=exact",             c("aux=exact", tbl, "burnin=100"),            "burnin has no effect"),
	list("ndg=exact with a warm start",       c("ndg=exact", tbl),                          "need warm-start file none", ndg_file = warm),
	list("ndg=exact with the normal prior",   c("ndg=exact", tbl),                          "need prior type ndg", prior = "normal"),
	list("hull flag with the uniform prior",  c("hull=adaptive"),                           "need prior type ndg", prior = "uniform"),
	list("hull=frozen without hull_file",     c("hull=frozen"),                             "hull=frozen needs hull_file"),
	list("hull_file without hull=frozen",     c(hf),                                        "hull_file is only used"),
	list("hull=frozen with a warm start",     c("hull=frozen", hf),                         "need warm-start file none", ndg_file = warm),
	list("ndg=exact with hull=frozen",        c("ndg=exact", tbl, "hull=frozen", hf),       "cannot be combined"),
	list("ndg=exact with hull dumps",         c("ndg=exact", tbl, "hull_dump_at=0", "hull_dump_prefix=x"), "cannot be combined"),
	list("dump list without prefix",          c("hull_dump_at=0,10"),                       "must be given together"),
	list("dump prefix without list",          c("hull_dump_prefix=x"),                      "must be given together"),
	list("dump list with an empty entry",     c("hull_dump_at=0,,10", "hull_dump_prefix=x"), "comma-separated list"),
	list("dump list with a trailing comma",   c("hull_dump_at=0,10,", "hull_dump_prefix=x"), "comma-separated list"),
	list("missing table file",                c("ndg=exact", "table=/nonexistent/g7_table.txt"), "cannot open oracle table"),
	list("table with a wrong header",         c("ndg=exact", paste0("table=", bad_header)), "must start with the header"),
	list("table with a wrong interior flag",  c("ndg=exact", paste0("table=", bad_flag)),   "hull test gives"),
	list("table missing a state",             c("ndg=exact", paste0("table=", bad_sum)),    "multiplicities sum to"),
	list("hull file with 2 vertices",         c("hull=frozen", paste0("hull_file=", bad_hull)), "fewer than 3 vertices")
)

for (b in bad) {
	r = run_hmc(paste("bad", b[[1]]), b[[2]], iters = 10,
	            prior    = if (is.null(b$prior))    "ndg"  else b$prior,
	            ndg_file = if (is.null(b$ndg_file)) "none" else b$ndg_file)
	msg_ok = any(grepl("ERROR", r$stderr)) && any(grepl(b[[3]], r$stderr, fixed = TRUE))
	rec(sprintf("%-34s -> exit %d, \"%s\"", b[[1]], r$rc, b[[3]]),
	    r$rc != 0 && msg_ok && !file.exists(r$results))
}

cat(sprintf("\n=== T4 summary: %d passed, %d failed ===\n", n_pass, n_fail))
if (n_fail > 0) quit(save = "no", status = 1)
