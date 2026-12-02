#ifndef ORACLE_H
#define ORACLE_H

#include <stdlib.h>
#include <gsl/gsl_rng.h>

/*
	oracle.h
	========

	Exact enumeration oracle for the n = 7 benchmark
	(../benchmark/PLAN.md, section 4). Reached only through the opt-in
	driver flags aux=exact and ndg=exact; the production sampler never
	uses it.

	The table lists every attainable sufficient statistic g_k = (e_k, t_k)
	(edges, two-stars) with its multiplicity f_k, the number of graphs on
	n nodes with that statistic, and whether g_k lies strictly inside the
	convex hull of all attainable statistics. Under the ERGM at theta

	    r_k(theta) = f_k exp(theta' g_k) / sum_j f_j exp(theta' g_j).

	File format (written by ../benchmark/R/00_table.R): a header line
	"e t f interior", then one row of four integers per state.
*/

typedef struct oracle {
	int     K;          /* number of attainable (e, t) states               */
	int    *e;          /* edge counts                                       */
	int    *t;          /* two-star counts                                   */
	double *logf;       /* log multiplicities                                */
	int    *interior;   /* 1 if strictly inside the true convex hull         */
	double  total_f;    /* sum of the multiplicities (2^ndyads if complete)  */
	double *work;       /* K scratch weights for oracle_draw                 */
} ORACLE;

/* Read a table file. Returns NULL, with a message on stderr, on any
   format error: missing header, a non-integer or negative field, a zero
   multiplicity, an interior flag other than 0/1, a duplicate (e, t), or
   no rows at all. */
ORACLE *oracle_load(const char *path);
void    oracle_free(ORACLE *o);

/* Consistency checks against the observed graph's size: every state lies
   in [0, s1_max] x [0, s2_max], the multiplicities sum to 2^ndyads, at
   least one state is interior, and the interior column equals the
   strict-interior test of the C hull (hull.c) built from the table's own
   states. Returns 0 if all pass, nonzero (with a message) otherwise. */
int     oracle_check(const ORACLE *o, int s1_max, int s2_max, size_t ndyads);

/* Fill out[i][0] = e and out[i][1] = t, i = 0..n-1, with iid draws from
   r(theta), in the same column order as the TNT sampler's samp_stats.
   Builds one gsl_ran_discrete table per call and frees it before
   returning. Exits the program on a non-finite theta. */
void    oracle_draw(ORACLE *o, const double *theta, size_t n, gsl_rng *rng, size_t **out);

#endif
