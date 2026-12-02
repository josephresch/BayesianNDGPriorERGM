# 00_table.R
# -----------------------------------------------------------------------
# Shared objects for the Section 6.3 benchmark (benchmark/PLAN.md, section 1):
#
#   benchmark/data/g7_table.txt      the 144 attainable (e, t) pairs of the
#                                    n = 7 two-star model, columns
#                                    "e t f interior"; read by the sampler's
#                                    oracle (table=) and by the R scripts
#   benchmark/data/hull_true.txt     all 144 pairs in the warm-start format:
#                                    the true hull for variant B (hull=frozen)
#   benchmark/data/g7_obs_7_8.txt    observed graph with (e, t) = (7, 8)
#   benchmark/data/g7_obs_7_17.txt   observed graph with (e, t) = (7, 17)
#
# The (7, 14) observation is the existing data/g7.txt.
#
# The table aggregates the full enumeration in data/g7.RData and
# data/g7kstars.RData exactly as 05_run_hmc_replicates.R does. `interior`
# is an exact integer test: strictly inside every edge of the convex hull
# of the 144 pairs. data/inhull.RDS is a 2101 x 2101 mu-grid indicator,
# not a per-pair table, and is not used.
#
# Run from two-star-n7/:   Rscript benchmark/R/00_table.R
# -----------------------------------------------------------------------

options(scipen = 999)

if (!file.exists("data/g7.RData") || !dir.exists("benchmark")) {
	stop("Run from two-star-n7/:  Rscript benchmark/R/00_table.R")
}

out_dir = "benchmark/data"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# -----------------------------------------------------------------------
#   144-PAIR TABLE (same aggregation as 05_run_hmc_replicates.R)
# -----------------------------------------------------------------------
load("data/g7.RData")
load("data/g7kstars.RData")
edges    = rowSums(g7)
twostars = g7kstars[, 3]
stopifnot(length(edges) == 2^21, all(edges == g7kstars[, 2] / 2))

et   = edges + 22 * twostars
freq = table(et)
etn  = as.numeric(names(freq))
etk  = trunc(etn / 22)
ete  = etn - 22 * etk
tab  = data.frame(e = as.integer(ete), t = as.integer(etk), f = as.integer(freq))
tab  = tab[order(tab$e, tab$t), ]
rownames(tab) = NULL
rm(g7, g7kstars, edges, twostars, et, freq, etn, etk, ete)

# -----------------------------------------------------------------------
#   EXACT INTEGER CONVEX HULL
# -----------------------------------------------------------------------
# cross(o, a, b) > 0 iff o -> a -> b turns counter-clockwise
cross = function(o, a, b) (a[1] - o[1]) * (b[2] - o[2]) - (a[2] - o[2]) * (b[1] - o[1])

# Andrew's monotone chain; collinear points are dropped, so only corners remain
hull_ccw = function(P) {
	P = P[order(P[, 1], P[, 2]), , drop = FALSE]
	chain = function(idx) {
		h = list()
		for (i in idx) {
			while (length(h) >= 2 && cross(h[[length(h) - 1]], h[[length(h)]], P[i, ]) <= 0) h[[length(h)]] = NULL
			h[[length(h) + 1]] = P[i, ]
		}
		h
	}
	lower = chain(seq_len(nrow(P)))
	upper = chain(rev(seq_len(nrow(P))))
	do.call(rbind, c(lower[-length(lower)], upper[-length(upper)]))
}

# strictly inside every directed edge of the CCW polygon V
strictly_inside = function(p, V) {
	k = nrow(V)
	all(vapply(seq_len(k), function(i) {
		j = if (i == k) 1 else i + 1
		(V[j, 1] - V[i, 1]) * (p[2] - V[i, 2]) - (V[j, 2] - V[i, 2]) * (p[1] - V[i, 1]) > 0
	}, logical(1)))
}

P = as.matrix(tab[, c("e", "t")])
V = hull_ccw(P)
tab$interior = as.integer(apply(P, 1, strictly_inside, V = V))

# -----------------------------------------------------------------------
#   CHECKS (PLAN.md, section 1)
# -----------------------------------------------------------------------
stopifnot(nrow(tab) == 144, sum(tab$f) == 2^21)
stopifnot(sum(tab$interior) == 122, sum(tab$interior == 0) == 22)

V_expected = rbind(c(0, 0), c(3, 0), c(4, 1), c(7, 7), c(10, 19),
                   c(11, 24), c(14, 42), c(17, 66), c(18, 75), c(21, 105))
stopifnot(identical(unname(V) + 0, V_expected + 0))

# the upper edge is the chord (0,0)-(21,105): t <= 5e, equality only there
stopifnot(all(tab$t <= 5 * tab$e),
          identical(which(tab$t == 5 * tab$e), which((tab$e == 0 & tab$t == 0) | (tab$e == 21 & tab$t == 105))))

# so the boundary is exactly one minimum-t state per edge count
bnd = tab[tab$interior == 0, ]
stopifnot(identical(sort(bnd$e), 0:21),
          all(vapply(0:21, function(e) bnd$t[bnd$e == e] == min(tab$t[tab$e == e]), logical(1))))

obs = data.frame(e = c(7, 7, 7), t = c(14, 8, 17), f = c(3990, 10500, 105))
for (i in seq_len(nrow(obs))) {
	r = tab[tab$e == obs$e[i] & tab$t == obs$t[i], ]
	stopifnot(nrow(r) == 1, r$f == obs$f[i], r$interior == 1)
}

# -----------------------------------------------------------------------
#   WRITE the table and the true-hull file
# -----------------------------------------------------------------------
table_file = file.path(out_dir, "g7_table.txt")
write.table(tab[, c("e", "t", "f", "interior")], table_file,
            row.names = FALSE, col.names = TRUE, quote = FALSE, sep = " ")
stopifnot(identical(read.table(table_file, header = TRUE), tab))

# warm-start format (as 03_build_ndg_prior.R writes it): row count, then "s1 s2"
hull_file = file.path(out_dir, "hull_true.txt")
con = file(hull_file, "w")
writeLines(formatC(nrow(tab), format = "d"), con)
write.table(tab[, c("e", "t")], con, row.names = FALSE, col.names = FALSE, sep = " ")
close(con)

# -----------------------------------------------------------------------
#   OBSERVED GRAPHS, in the format of data/g7.txt ("graphformat 1",
#   "nnodes 7", then the 7 x 7 adjacency matrix, one row per line)
# -----------------------------------------------------------------------
write_graph = function(edge_list, file) {
	adj = matrix(0L, 7, 7)
	for (k in seq_len(nrow(edge_list))) {
		i = edge_list[k, 1] + 1; j = edge_list[k, 2] + 1   # nodes are 0-based in the plan
		adj[i, j] = 1L; adj[j, i] = 1L
	}
	writeLines(c("graphformat 1", "nnodes 7",
	             apply(adj, 1, function(r) paste0(paste(r, collapse = " "), " "))), file)
}

graph_et = function(file) {
	x = readLines(file)
	stopifnot(length(x) == 9, x[1] == "graphformat 1", x[2] == "nnodes 7")
	adj = do.call(rbind, lapply(strsplit(trimws(x[3:9]), " "), as.integer))
	stopifnot(dim(adj) == c(7, 7), isSymmetric(adj), all(diag(adj) == 0), all(adj %in% 0:1))
	deg = rowSums(adj)
	c(e = sum(adj[upper.tri(adj)]), t = sum(choose(deg, 2)))
}

# (7, 8): 6-cycle 0-1-2-3-4-5-0 plus edge 0-6
obs_7_8 = file.path(out_dir, "g7_obs_7_8.txt")
write_graph(rbind(c(0, 1), c(1, 2), c(2, 3), c(3, 4), c(4, 5), c(5, 0), c(0, 6)), obs_7_8)

# (7, 17): star centred at node 0 with leaves 1..6, plus edge 1-2
obs_7_17 = file.path(out_dir, "g7_obs_7_17.txt")
write_graph(rbind(cbind(0, 1:6), c(1, 2)), obs_7_17)

stopifnot(identical(graph_et("data/g7.txt"), c(e = 7, t = 14)),
          identical(graph_et(obs_7_8),       c(e = 7, t = 8)),
          identical(graph_et(obs_7_17),      c(e = 7, t = 17)))

cat(sprintf("Wrote %s: %d pairs, sum f = %d, %d interior, %d boundary\n",
            table_file, nrow(tab), sum(tab$f), sum(tab$interior), sum(tab$interior == 0)))
cat(sprintf("Hull vertices (CCW): %s\n", paste(sprintf("(%d,%d)", V[, 1], V[, 2]), collapse = " ")))
cat(sprintf("Wrote %s (true hull, %d points)\n", hull_file, nrow(tab)))
cat(sprintf("Wrote %s and %s; (e, t) checked for both and for data/g7.txt\n", obs_7_8, obs_7_17))
