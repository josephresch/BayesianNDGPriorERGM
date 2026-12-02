/*
	oracle.c
	========

	Exact enumeration oracle for the n = 7 benchmark; see oracle.h.

	Used only through the opt-in driver flags:
	  aux=exact  oracle_draw replaces the TNT sampler at every leapfrog
	             node in hmc.c (exact iid auxiliary statistics).
	  ndg=exact  prior.c (PRIOR_NDG_EXACT) evaluates the exact
	             non-degeneracy probability from the same table.
*/

#include "oracle.h"
#include "hull.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_randist.h>

#define NEG_INF (-1.0/0.0)

/* A table field must be a whole number in [lo, 1e9]. */
static int oracle_whole(double v, double lo)
{
	return v >= lo && v <= 1e9 && v == floor(v);
}

ORACLE *oracle_load(const char *path)
{
	FILE   *fp;
	ORACLE *o;
	char    h[4][32];
	double  v[4];
	double  total = 0.0;
	int     cap = 256;
	int     ret, i, j;

	if(!path) return NULL;
	fp = fopen(path, "r");
	if(!fp)
	{
		fprintf(stderr, "ERROR: cannot open oracle table: %s\n", path);
		return NULL;
	}

	if(fscanf(fp, "%31s %31s %31s %31s", h[0], h[1], h[2], h[3]) != 4 ||
	   strcmp(h[0], "e") != 0 || strcmp(h[1], "t") != 0 ||
	   strcmp(h[2], "f") != 0 || strcmp(h[3], "interior") != 0)
	{
		fprintf(stderr, "ERROR: oracle table %s must start with the header \"e t f interior\"\n", path);
		fclose(fp);
		return NULL;
	}

	o = calloc(1, sizeof(ORACLE));
	if(!o) { fclose(fp); return NULL; }
	o->e        = malloc((size_t)cap * sizeof(int));
	o->t        = malloc((size_t)cap * sizeof(int));
	o->logf     = malloc((size_t)cap * sizeof(double));
	o->interior = malloc((size_t)cap * sizeof(int));
	if(!o->e || !o->t || !o->logf || !o->interior)
	{
		fclose(fp);
		oracle_free(o);
		return NULL;
	}

	while((ret = fscanf(fp, "%lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3])) == 4)
	{
		if(!oracle_whole(v[0], 0.0) || !oracle_whole(v[1], 0.0) ||
		   !oracle_whole(v[2], 1.0) || (v[3] != 0.0 && v[3] != 1.0))
		{
			fprintf(stderr, "ERROR: oracle table %s, row %d: expected e, t >= 0, f >= 1 (whole numbers) and interior 0 or 1\n",
			        path, o->K + 1);
			fclose(fp);
			oracle_free(o);
			return NULL;
		}

		if(o->K == cap)
		{
			int *ne, *nt, *ni;
			double *nl;
			cap *= 2;
			ne = realloc(o->e,        (size_t)cap * sizeof(int));    if(ne) o->e        = ne;
			nt = realloc(o->t,        (size_t)cap * sizeof(int));    if(nt) o->t        = nt;
			nl = realloc(o->logf,     (size_t)cap * sizeof(double)); if(nl) o->logf     = nl;
			ni = realloc(o->interior, (size_t)cap * sizeof(int));    if(ni) o->interior = ni;
			if(!ne || !nt || !nl || !ni)
			{
				fclose(fp);
				oracle_free(o);
				return NULL;
			}
		}

		o->e[o->K]        = (int)v[0];
		o->t[o->K]        = (int)v[1];
		o->logf[o->K]     = log(v[2]);
		o->interior[o->K] = (int)v[3];
		total += v[2];
		o->K++;
	}

	if(ret != EOF)
	{
		fprintf(stderr, "ERROR: oracle table %s: parse error after row %d (expected 4 numbers per row)\n", path, o->K);
		fclose(fp);
		oracle_free(o);
		return NULL;
	}
	fclose(fp);

	if(o->K == 0)
	{
		fprintf(stderr, "ERROR: oracle table %s has no rows\n", path);
		oracle_free(o);
		return NULL;
	}

	for(i = 0; i < o->K; ++i)
	{
		for(j = i + 1; j < o->K; ++j)
		{
			if(o->e[i] == o->e[j] && o->t[i] == o->t[j])
			{
				fprintf(stderr, "ERROR: oracle table %s lists (%d, %d) twice\n", path, o->e[i], o->t[i]);
				oracle_free(o);
				return NULL;
			}
		}
	}

	o->work = malloc((size_t)o->K * sizeof(double));
	if(!o->work) { oracle_free(o); return NULL; }
	o->total_f = total;

	return o;
}

void oracle_free(ORACLE *o)
{
	if(!o) return;
	free(o->e);
	free(o->t);
	free(o->logf);
	free(o->interior);
	free(o->work);
	free(o);
}

int oracle_check(const ORACLE *o, int s1_max, int s2_max, size_t ndyads)
{
	HULL *h;
	int   k, n_interior = 0, bad = 0;

	if(!o) return 1;

	for(k = 0; k < o->K; ++k)
	{
		if(o->e[k] > s1_max || o->t[k] > s2_max)
		{
			fprintf(stderr, "ERROR: oracle state (%d, %d) is outside [0,%d] x [0,%d]\n",
			        o->e[k], o->t[k], s1_max, s2_max);
			return 1;
		}
		n_interior += o->interior[k];
	}

	if(o->total_f != ldexp(1.0, (int)ndyads))
	{
		fprintf(stderr, "ERROR: oracle multiplicities sum to %.0f, expected 2^%zu = %.0f\n",
		        o->total_f, ndyads, ldexp(1.0, (int)ndyads));
		return 1;
	}

	if(n_interior == 0)
	{
		fprintf(stderr, "ERROR: oracle table has no interior state\n");
		return 1;
	}

	/* The interior column must agree with the C hull of the table's own states. */
	h = hull_create(s1_max, s2_max);
	if(!h) return 1;
	for(k = 0; k < o->K; ++k)
		hull_add(h, o->e[k], o->t[k]);
	for(k = 0; k < o->K; ++k)
	{
		int c = hull_is_interior_geom(h, o->e[k], o->t[k]);
		if(c != o->interior[k])
		{
			fprintf(stderr, "ERROR: oracle interior flag of (%d, %d) is %d, but the hull test gives %d\n",
			        o->e[k], o->t[k], o->interior[k], c);
			bad = 1;
		}
	}
	hull_destroy(h);

	return bad;
}

void oracle_draw(ORACLE *o, const double *theta, size_t n, gsl_rng *rng, size_t **out)
{
	gsl_ran_discrete_t *table;
	double zmax = NEG_INF;
	size_t i;
	int    k;

	/* log of the unnormalised weights f_k exp(theta' g_k), shifted by their max */
	for(k = 0; k < o->K; ++k)
	{
		o->work[k] = o->logf[k] + theta[0] * (double)o->e[k] + theta[1] * (double)o->t[k];
		if(o->work[k] > zmax) zmax = o->work[k];
	}
	if(!isfinite(zmax))
	{
		fprintf(stderr, "ERROR: oracle_draw called at a non-finite theta (%g, %g)\n", theta[0], theta[1]);
		exit(EXIT_FAILURE);
	}
	for(k = 0; k < o->K; ++k)
		o->work[k] = exp(o->work[k] - zmax);

	table = gsl_ran_discrete_preproc((size_t)o->K, o->work);
	for(i = 0; i < n; ++i)
	{
		size_t j = gsl_ran_discrete(rng, table);
		out[i][0] = (size_t)o->e[j];
		out[i][1] = (size_t)o->t[j];
	}
	gsl_ran_discrete_free(table);
}
