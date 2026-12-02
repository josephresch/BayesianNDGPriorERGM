/*
	test_bench.c

	C side of the benchmark tests T1-T3 (../benchmark/PLAN.md, section 4).
	It only writes a plain-text dump; ../benchmark/tests/test_T123_oracle.R
	compares the dump with independent R computations and decides
	pass/fail.

	usage: ./test_bench table=FILE out=FILE [hull=FILE ...] [graph=FILE ...]

	Dump lines (whitespace separated):
	  T1     p theta0 theta1 logprior grad0 grad1   exact prior through prior.c
	  T1POOL p same                                 1 if prior_ndg_set_pool left it unchanged
	  T2     j theta0 theta1 k count                draws per table state k at theta j
	  T2BAD  j n                                    draws that matched no table state
	  T2REP  same                                   1 if the same seed gave the same draws
	  T3     h k e t interior                       frozen hull h, table state k
	  T3GROW h observed_before observed_after
	  T3FAIL h                                      hull file h could not be frozen
	  GRAPH  g nnodes edges twostars                observed graph g as the sampler reads it
*/

#include "prior.h"
#include "hull.h"
#include "oracle.h"
#include "graph_2410.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gsl/gsl_rng.h>

#define MAX_FILES  64
#define T2_DRAWS   1000000
#define T2_BATCH   10          /* hmc.c draws ndraws = 10 per node by default */
#define T2REP_N    1000

/* T1: a_C from near 1 (MAP, origin) down to small (mostly empty or mostly complete graphs) */
static const double T1_THETA[5][2] = {
	{-2.4783349784476716, 0.4694443750091412},   /* MAP  */
	{-3.0385268905675438, 0.6771034983042240},   /* MPLE */
	{ 0.0,                0.0},
	{-6.0,                0.2},
	{-1.0,                0.8}
};

/* T2: unimodal interior (MAP), bimodal (MPLE), uniform over graphs (origin) */
static const double T2_THETA[3][2] = {
	{-2.4783349784476716, 0.4694443750091412},
	{-3.0385268905675438, 0.6771034983042240},
	{ 0.0,                0.0}
};

int main(int argc, char **argv)
{
	const char *table_file = NULL, *out_file = NULL;
	const char *hull_files[MAX_FILES], *graph_files[MAX_FILES];
	int n_hull = 0, n_graph = 0;
	int a, k, s1_max = 0, s2_max = 0;
	ORACLE *o;
	FILE *out;
	gsl_rng *rng;
	size_t i;

	for(a = 1; a < argc; ++a)
	{
		if(strncmp(argv[a], "table=", 6) == 0)                          table_file = argv[a] + 6;
		else if(strncmp(argv[a], "out=", 4) == 0)                       out_file   = argv[a] + 4;
		else if(strncmp(argv[a], "hull=", 5) == 0  && n_hull  < MAX_FILES) hull_files[n_hull++]   = argv[a] + 5;
		else if(strncmp(argv[a], "graph=", 6) == 0 && n_graph < MAX_FILES) graph_files[n_graph++] = argv[a] + 6;
		else
		{
			fprintf(stderr, "usage: %s table=FILE out=FILE [hull=FILE ...] [graph=FILE ...]\n", argv[0]);
			return EXIT_FAILURE;
		}
	}
	if(!table_file || !out_file)
	{
		fprintf(stderr, "usage: %s table=FILE out=FILE [hull=FILE ...] [graph=FILE ...]\n", argv[0]);
		return EXIT_FAILURE;
	}

	o = oracle_load(table_file);
	if(!o) return EXIT_FAILURE;
	for(k = 0; k < o->K; ++k)
	{
		if(o->e[k] > s1_max) s1_max = o->e[k];
		if(o->t[k] > s2_max) s2_max = o->t[k];
	}

	out = fopen(out_file, "w");
	if(!out) { fprintf(stderr, "cannot open %s\n", out_file); oracle_free(o); return EXIT_FAILURE; }

	/* ---- T1: exact prior, value and gradient, p = 1 and 10 ---- */
	{
		const double ps[2] = {1.0, 10.0};
		int ip, it;
		for(ip = 0; ip < 2; ++ip)
		{
			PRIOR *pr = prior_create_ndg_exact(o, ps[ip]);
			double lp0, lp1, g[2];
			int junk_e[3] = {0, 7, 21}, junk_t[3] = {0, 14, 105};

			for(it = 0; it < 5; ++it)
			{
				double th[2] = {T1_THETA[it][0], T1_THETA[it][1]};
				double lp = prior_log_density(pr, th);
				prior_log_gradient(pr, th, g);
				fprintf(out, "T1 %g %.17g %.17g %.17g %.17g %.17g\n", ps[ip], th[0], th[1], lp, g[0], g[1]);
			}

			/* the exact prior must ignore the IS pool */
			{
				double th[2] = {T1_THETA[0][0], T1_THETA[0][1]};
				double tr[2] = {1.0, -1.0};
				double g2[2];
				lp0 = prior_log_density(pr, th);
				prior_log_gradient(pr, th, g);
				prior_ndg_set_pool(pr, junk_e, junk_t, 3, tr);
				lp1 = prior_log_density(pr, th);
				prior_log_gradient(pr, th, g2);
				fprintf(out, "T1POOL %g %d\n", ps[ip], lp0 == lp1 && g[0] == g2[0] && g[1] == g2[1]);
			}
			prior_destroy(pr);
		}
	}

	/* ---- T2: exact sampler, 10^6 draws per theta in batches of 10 ---- */
	rng = gsl_rng_alloc(gsl_rng_mt19937);
	{
		size_t stride = (size_t)s2_max + 1;
		int *index = malloc(((size_t)s1_max + 1) * stride * sizeof(int));
		size_t *rows[T2_BATCH], cell[T2_BATCH][2];
		long *count = malloc((size_t)o->K * sizeof(long));
		int j;

		for(i = 0; i < ((size_t)s1_max + 1) * stride; ++i) index[i] = -1;
		for(k = 0; k < o->K; ++k) index[(size_t)o->e[k] * stride + (size_t)o->t[k]] = k;
		for(i = 0; i < T2_BATCH; ++i) rows[i] = cell[i];

		for(j = 0; j < 3; ++j)
		{
			double th[2] = {T2_THETA[j][0], T2_THETA[j][1]};
			long bad = 0;
			size_t b;

			gsl_rng_set(rng, 1000 + (unsigned long)j);
			for(k = 0; k < o->K; ++k) count[k] = 0;
			for(b = 0; b < T2_DRAWS / T2_BATCH; ++b)
			{
				oracle_draw(o, th, T2_BATCH, rng, rows);
				for(i = 0; i < T2_BATCH; ++i)
				{
					int idx = (rows[i][0] <= (size_t)s1_max && rows[i][1] <= (size_t)s2_max)
					          ? index[rows[i][0] * stride + rows[i][1]] : -1;
					if(idx < 0) bad++;
					else        count[idx]++;
				}
			}
			for(k = 0; k < o->K; ++k)
				fprintf(out, "T2 %d %.17g %.17g %d %ld\n", j, th[0], th[1], k, count[k]);
			fprintf(out, "T2BAD %d %ld\n", j, bad);
		}

		/* same seed, same draws */
		{
			size_t first[T2REP_N][2];
			size_t b;
			int same = 1, rep;
			for(rep = 0; rep < 2; ++rep)
			{
				gsl_rng_set(rng, 777);
				for(b = 0; b < T2REP_N / T2_BATCH; ++b)
				{
					oracle_draw(o, T2_THETA[1], T2_BATCH, rng, rows);
					for(i = 0; i < T2_BATCH; ++i)
					{
						size_t n = b * T2_BATCH + i;
						if(rep == 0) { first[n][0] = rows[i][0]; first[n][1] = rows[i][1]; }
						else if(first[n][0] != rows[i][0] || first[n][1] != rows[i][1]) same = 0;
					}
				}
			}
			fprintf(out, "T2REP %d\n", same);
		}

		free(index);
		free(count);
	}
	gsl_rng_free(rng);

	/* ---- T3: frozen hulls, built as the driver builds them for hull=frozen ---- */
	{
		int *pe = malloc((size_t)o->K * sizeof(int));
		int *pt = malloc((size_t)o->K * sizeof(int));
		double tref[2] = {0.0, 0.0};
		int h;

		for(k = 0; k < o->K; ++k) { pe[k] = o->e[k]; pt[k] = o->t[k]; }

		for(h = 0; h < n_hull; ++h)
		{
			PRIOR *pr = prior_create_ndg(s1_max, s2_max, 1.0);
			size_t before, after;

			if(!pr || prior_ndg_freeze_hull(pr, hull_files[h]) != 0)
			{
				fprintf(out, "T3FAIL %d\n", h);
				prior_destroy(pr);
				continue;
			}
			before = hull_n_observed(pr->ndg_hull);
			prior_ndg_set_pool(pr, pe, pt, o->K, tref);
			after  = hull_n_observed(pr->ndg_hull);

			for(k = 0; k < o->K; ++k)
				fprintf(out, "T3 %d %d %d %d %d\n", h, k, o->e[k], o->t[k], pr->ndg_in_hull[k]);
			fprintf(out, "T3GROW %d %zu %zu\n", h, before, after);
			prior_destroy(pr);
		}
		free(pe);
		free(pt);
	}

	/* ---- observed graphs as the sampler's reader sees them ---- */
	for(a = 0; a < n_graph; ++a)
	{
		GRAPH *G = loadGRAPH((char *)graph_files[a]);
		if(!G) { fprintf(out, "GRAPH %d -1 -1 -1\n", a); continue; }
		fprintf(out, "GRAPH %d %zu %zu %zu\n", a, G->nnodes, G->nedges, get_stars(G, 2));
		destroyGRAPH(G);
	}

	fclose(out);
	oracle_free(o);
	return EXIT_SUCCESS;
}
