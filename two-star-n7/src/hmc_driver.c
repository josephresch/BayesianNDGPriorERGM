#include "hmc.h"
#include "oracle.h"
#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <errno.h>

#define INF 1.0/0.0
#define NINF -1.0/0.0

/*
	Optional benchmark flags (../benchmark/PLAN.md, section 4)
	----------------------------------------------------------
	Any number of key=value arguments may follow the 18 positional ones.
	With none, the sampler runs exactly as before. Each flag may be given
	once; anything malformed, unknown, contradictory, or that would be
	silently ignored stops the run with an error.

	  ndraws=N             auxiliary draws per leapfrog node (default 10)
	  burnin=B             TNT burn-in per node (default 500); the gap
	                       stays positional (args[7])
	  eps=E L=K            fixed step size and number of leapfrog steps
	                       from iteration 0, no dual averaging (both or
	                       neither)
	  aux=tnt|exact        auxiliary draws from the TNT sampler (default)
	                       or exact iid draws from the oracle table
	  ndg=is|exact         NDG prior by importance sampling, Eq. (14)
	                       (default), or exact from the oracle table
	  table=FILE           oracle table ("e t f interior"), needed by
	                       either exact mode
	  hull=adaptive|frozen NDG hull grown from the draws (default), or
	                       built once from hull_file and never grown
	  hull_file=FILE       frozen-hull points, in the warm-start format
	  hull_dump_at=i,j,... dump the NDG hull after these iterations
	  hull_dump_prefix=P   dump file is <P><iteration>.txt

	ndg=exact and hull=frozen need prior type "ndg" with warm-start file
	"none", so that nothing else seeds a hull.
*/
typedef struct {
	int         any;            /* 1 if any flag was given                    */
	size_t      ndraws;         /* 0 = not given                              */
	size_t      burnin;         /* 0 = not given                              */
	int         fixed_tuning;   /* eps= and L= given                          */
	double      eps;
	size_t      L;
	int         aux_exact;
	int         ndg_exact;
	int         hull_frozen;
	const char *table;
	const char *hull_file;
	size_t     *dump_at;
	size_t      n_dump;
	const char *dump_prefix;
	char       *summary;        /* the flags as given, for stdout and the log */
} BENCH_OPTS;

/* A whole number >= 1, decimal digits only. */
static int bench_count(const char *key, const char *s, size_t *out)
{
	char *end;
	unsigned long long v;

	if(*s >= '0' && *s <= '9')
	{
		errno = 0;
		v = strtoull(s, &end, 10);
		if(errno == 0 && *end == '\0' && v >= 1)
		{
			*out = (size_t)v;
			return 0;
		}
	}
	fprintf(stderr, "ERROR: %s must be a whole number >= 1, got \"%s\"\n", key, s);
	return 1;
}

/* A finite number > 0. */
static int bench_positive(const char *key, const char *s, double *out)
{
	char *end;
	double v;

	errno = 0;
	v = strtod(s, &end);
	if(end != s && *end == '\0' && errno == 0 && isfinite(v) && v > 0.0)
	{
		*out = v;
		return 0;
	}
	fprintf(stderr, "ERROR: %s must be a positive number, got \"%s\"\n", key, s);
	return 1;
}

/* Comma-separated iteration numbers, 0 allowed, e.g. "0,10,100,99999". */
static int bench_iterations(const char *s, size_t **out, size_t *n_out)
{
	const char *c, *p = s;
	size_t n = 1, i;
	size_t *v;

	for(c = s; *c != '\0'; ++c)
		if(*c == ',') n++;
	v = malloc(n * sizeof(size_t));
	if(!v) return 1;

	for(i = 0; i < n; ++i)
	{
		char *end = NULL;
		unsigned long long x = 0;
		int ok = (*p >= '0' && *p <= '9');
		if(ok)
		{
			errno = 0;
			x = strtoull(p, &end, 10);
			ok = (errno == 0 && (*end == ',' || *end == '\0'));
		}
		if(!ok)
		{
			fprintf(stderr, "ERROR: hull_dump_at must be a comma-separated list of iterations, got \"%s\"\n", s);
			free(v);
			return 1;
		}
		v[i] = (size_t)x;
		p = (*end == ',') ? end + 1 : end;
	}

	*out = v;
	*n_out = n;
	return 0;
}

static void bench_free(BENCH_OPTS *o)
{
	free(o->dump_at);
	free(o->summary);
	o->dump_at = NULL;
	o->summary = NULL;
}

/* Parse and validate args[19..]. Returns 0 if the flags are usable. */
static int bench_parse(int nargs, char **args, BENCH_OPTS *o)
{
	enum { K_NDRAWS, K_BURNIN, K_EPS, K_L, K_AUX, K_NDG, K_TABLE,
	       K_HULL, K_HULL_FILE, K_DUMP_AT, K_DUMP_PREFIX, K_COUNT };
	static const char *keys[K_COUNT] = { "ndraws", "burnin", "eps", "L", "aux", "ndg", "table",
	                                     "hull", "hull_file", "hull_dump_at", "hull_dump_prefix" };
	const char *val[K_COUNT] = { NULL };
	const char *prior_type = args[9];
	const char *ndg_file   = args[10];
	int    is_ndg = (strcmp(prior_type, "ndg") == 0);
	size_t len = 1;
	int    a, k;

	memset(o, 0, sizeof(*o));
	if(nargs <= 19) return 0;
	o->any = 1;

	/* split key=value; unknown and repeated keys are errors */
	for(a = 19; a < nargs; ++a)
	{
		const char *eq = strchr(args[a], '=');
		size_t klen;

		if(eq == NULL || eq == args[a] || eq[1] == '\0')
		{
			fprintf(stderr, "ERROR: optional arguments must be key=value, got \"%s\"\n", args[a]);
			return 1;
		}
		klen = (size_t)(eq - args[a]);
		for(k = 0; k < K_COUNT; ++k)
			if(strlen(keys[k]) == klen && strncmp(args[a], keys[k], klen) == 0) break;
		if(k == K_COUNT)
		{
			fprintf(stderr, "ERROR: unknown option \"%.*s\"\n", (int)klen, args[a]);
			return 1;
		}
		if(val[k] != NULL)
		{
			fprintf(stderr, "ERROR: option %s given more than once\n", keys[k]);
			return 1;
		}
		val[k] = eq + 1;
		len += strlen(args[a]) + 1;
	}

	/* the flags as given, for stdout and the log file */
	o->summary = malloc(len);
	if(!o->summary) return 1;
	o->summary[0] = '\0';
	for(a = 19; a < nargs; ++a)
	{
		if(a > 19) strcat(o->summary, " ");
		strcat(o->summary, args[a]);
	}

	/* values */
	if(val[K_NDRAWS] && bench_count("ndraws", val[K_NDRAWS], &o->ndraws)) return 1;
	if(val[K_BURNIN] && bench_count("burnin", val[K_BURNIN], &o->burnin)) return 1;
	if((val[K_EPS] == NULL) != (val[K_L] == NULL))
	{
		fprintf(stderr, "ERROR: eps and L must be given together\n");
		return 1;
	}
	if(val[K_EPS])
	{
		if(bench_positive("eps", val[K_EPS], &o->eps)) return 1;
		if(bench_count("L", val[K_L], &o->L)) return 1;
		o->fixed_tuning = 1;
	}
	if(val[K_AUX])
	{
		if(strcmp(val[K_AUX], "exact") == 0)    o->aux_exact = 1;
		else if(strcmp(val[K_AUX], "tnt") != 0)
		{
			fprintf(stderr, "ERROR: aux must be tnt or exact, got \"%s\"\n", val[K_AUX]);
			return 1;
		}
	}
	if(val[K_NDG])
	{
		if(strcmp(val[K_NDG], "exact") == 0)    o->ndg_exact = 1;
		else if(strcmp(val[K_NDG], "is") != 0)
		{
			fprintf(stderr, "ERROR: ndg must be is or exact, got \"%s\"\n", val[K_NDG]);
			return 1;
		}
	}
	if(val[K_HULL])
	{
		if(strcmp(val[K_HULL], "frozen") == 0)  o->hull_frozen = 1;
		else if(strcmp(val[K_HULL], "adaptive") != 0)
		{
			fprintf(stderr, "ERROR: hull must be adaptive or frozen, got \"%s\"\n", val[K_HULL]);
			return 1;
		}
	}
	o->table       = val[K_TABLE];
	o->hull_file   = val[K_HULL_FILE];
	o->dump_prefix = val[K_DUMP_PREFIX];
	if(val[K_DUMP_AT] && bench_iterations(val[K_DUMP_AT], &o->dump_at, &o->n_dump)) return 1;

	/* combinations */
	if(!is_ndg && (val[K_NDG] || val[K_HULL] || o->hull_file || o->dump_at || o->dump_prefix))
	{
		fprintf(stderr, "ERROR: ndg, hull, hull_file and hull dumps need prior type ndg, got %s\n", prior_type);
		return 1;
	}
	if(o->ndg_exact && (o->hull_frozen || o->dump_at || o->dump_prefix))
	{
		fprintf(stderr, "ERROR: ndg=exact has no hull, so it cannot be combined with hull=frozen or hull dumps\n");
		return 1;
	}
	if((o->ndg_exact || o->hull_frozen) && strcmp(ndg_file, "none") != 0)
	{
		fprintf(stderr, "ERROR: ndg=exact and hull=frozen need warm-start file none, got %s\n", ndg_file);
		return 1;
	}
	if(o->hull_frozen && !o->hull_file)
	{
		fprintf(stderr, "ERROR: hull=frozen needs hull_file=FILE\n");
		return 1;
	}
	if(o->hull_file && !o->hull_frozen)
	{
		fprintf(stderr, "ERROR: hull_file is only used with hull=frozen\n");
		return 1;
	}
	if((o->aux_exact || o->ndg_exact) && !o->table)
	{
		fprintf(stderr, "ERROR: aux=exact and ndg=exact need table=FILE\n");
		return 1;
	}
	if(o->table && !o->aux_exact && !o->ndg_exact)
	{
		fprintf(stderr, "ERROR: table is only used with aux=exact or ndg=exact\n");
		return 1;
	}
	if(o->burnin && o->aux_exact)
	{
		fprintf(stderr, "ERROR: burnin has no effect with aux=exact\n");
		return 1;
	}
	if((o->dump_at == NULL) != (o->dump_prefix == NULL))
	{
		fprintf(stderr, "ERROR: hull_dump_at and hull_dump_prefix must be given together\n");
		return 1;
	}

	return 0;
}

int main(int nargs, char **args)
{
	/*
		Expected arguments (19 = program name + 18, then optional flags):
		args[1]  = data file
		args[2]  = model ("es")
		args[3]  = theta_cur[0]
		args[4]  = theta_cur[1]
		args[5]  = sampler ("tnt")
		args[6]  = tnt_p
		args[7]  = grad_gap
		args[8]  = correction type ("una", "end", "bri")
		args[9]  = prior type ("normal", "uniform", "ndg")
		args[10] = ndg warm-start file (or "none" -- used only by ndg prior)
		args[11] = ndg strength p (ignored unless prior_type == "ndg")
		args[12] = seed
		args[13] = results file
		args[14] = log file
		args[15] = time file
		args[16] = target accept rate (delta for dual-averaging eps tuning)
		args[17] = main_iters (total HMC iterations; 0 triggers interactive prompt)
		args[18] = "yes"
		args[19..] = optional key=value benchmark flags (see BENCH_OPTS above)
	*/
	if(nargs < 19)
	{
		fprintf(stderr, "Usage: hmc data model theta0 theta1 sampler tnt_p grad_gap correction prior_type ndg_file ndg_p seed results log time target_accept main_iters yes [key=value ...]\n");
		return EXIT_FAILURE;
	}

	/* variables */
	size_t main_iters=0, nfrogs=0, grad_burnin=0, grad_ndraws=0, grad_gap=0, rng_seed=0, corr_type=0, endterms=0;
	double *theta_cur;
	double tntp;
	double hmc_eps = 0.0;
	double ndg_p_strength = 0.0;
	double target_accept = 0.0;
	int invalidmodel = 1;

	char inputline[1024];
	char results_filename[1024];
	char log_filename[1024];
	char time_filename[1024];
	char model_string[16];
	char prior_type[16];
	char ndg_file[1024];

	double int_time = 2.38/sqrt(2.0);

	gsl_rng *main_rng;

	GRAPH		*graph_orig;
	SAMPLER2	*tntsampler;
	PRIOR		*prior = NULL;

	/* optional benchmark flags; without them everything below runs as before */
	BENCH_OPTS bench;
	ORACLE     *oracle = NULL;
	HMC_OPTS   hopts;
	size_t     k;

	if(bench_parse(nargs, args, &bench) != 0)
	{
		bench_free(&bench);
		return EXIT_FAILURE;
	}

	/* logo */
	FILE *logo_file;
	char logo_line[4096];
	if((logo_file = fopen("logo_file", "r+")) != NULL)
	{
		while(fgets(logo_line, 4096, logo_file) != NULL) {
			printf("%s", logo_line);
		}
		fclose(logo_file);
	}

	if(bench.any)
		fprintf(stdout, "Options: %s\n", bench.summary);

	/* first read the graph data */
	do
	{
		sscanf(args[1], "%s", inputline);
		if(access(inputline, R_OK) != 0) printf("\t   ERROR: Check file exists!\n");
	}while(access(inputline, R_OK) != 0);

	graph_orig = loadGRAPH(inputline);

	/* check the model type */
	while(invalidmodel)
	{
		sscanf(args[2], "%s", model_string);

		if(strcmp(model_string, "es") == 0)
		{
			invalidmodel = 0;

			theta_cur = malloc(2*sizeof(double));

			sscanf(args[3], "%lf", &theta_cur[0]);
			sscanf(args[4], "%lf", &theta_cur[1]);
		}
		else
		{
			fprintf(stderr, "ERROR: Unsupported model\n");
			destroyGRAPH(graph_orig);
			return EXIT_FAILURE;
		}
	}

	/* sampler type */
	sscanf(args[5], "%s", inputline);

	if(strcmp(inputline, "tnt") == 0)
	{
		do{
			sscanf(args[6], "%lf", &tntp);
		}while((tntp <= 0.0) || (tntp >= 1.0));
	}
	else
	{
		fprintf(stderr, "ERROR: Unsupported sampler\n");
		destroyGRAPH(graph_orig);
		return EXIT_FAILURE;
	}

	/* read iterations and check */
	sscanf(args[17], "%zu", &main_iters);
	while(main_iters == 0)	{printf("\t Iterations (main): "); scanf("%zu", &main_iters);}
	grad_burnin = 500;  /* reduced from 5000: g7 has 7 nodes (21 dyads) vs karate 34 nodes (561 dyads) */
	grad_ndraws = 10;
	if(bench.burnin) grad_burnin = bench.burnin;   /* burnin= */
	if(bench.ndraws) grad_ndraws = bench.ndraws;   /* ndraws= */
	while(grad_burnin == 0) 	{printf("\t Burn in (gradient): "); scanf("%zu", &grad_burnin);}
	while(grad_ndraws == 0) 	{printf("\t Number of draws (gradient): ");	scanf("%zu", &grad_ndraws);}
	sscanf(args[7], "%zu", &grad_gap);
	hmc_eps = 1.0;
	while(hmc_eps <= 0.0) {printf("\t HMC step size: "); scanf("%lf", &hmc_eps);}
	nfrogs = (size_t) int_time/hmc_eps;
	while(nfrogs == 0.0) {printf("\t HMC leapfrogs: "); scanf("%zu", &nfrogs);}
	if(bench.fixed_tuning)   /* eps= and L=: fixed for the whole run */
	{
		hmc_eps = bench.eps;
		nfrogs  = bench.L;
	}
	for(k = 0; k < bench.n_dump; ++k)
	{
		if(bench.dump_at[k] >= main_iters)
			fprintf(stderr, "WARNING: hull_dump_at iteration %zu is past the last iteration (%zu); it will not be written\n",
			        bench.dump_at[k], main_iters - 1);
	}

	/* correction type */
	sscanf(args[8], "%s", inputline);
	if(strcmp(inputline, "una") == 0 ) {
		corr_type = 1;
	}
	else if(strcmp(inputline, "end") == 0) {
		printf("\t\tHow many terms: "); scanf("%zu", &endterms);
		corr_type = 2;
	}
	else if(strcmp(inputline, "bri") == 0) {
		corr_type = 3;
	}
	else {
		fprintf(stderr, "ERROR: Unsupported correction\n");
		destroyGRAPH(graph_orig);
		return EXIT_FAILURE;
	}

	/* benchmark: enumeration table for aux=exact and ndg=exact */
	if(bench.table != NULL)
	{
		int nn     = graph_orig->nnodes;
		int s1_max = nn * (nn - 1) / 2;
		int s2_max = nn * (nn - 1) * (nn - 2) / 2;

		oracle = oracle_load(bench.table);
		if(oracle == NULL || oracle_check(oracle, s1_max, s2_max, graph_orig->ndyads) != 0)
		{
			fprintf(stderr, "ERROR: unusable oracle table %s\n", bench.table);
			oracle_free(oracle);
			bench_free(&bench);
			destroyGRAPH(graph_orig);
			free(theta_cur);
			return EXIT_FAILURE;
		}
		fprintf(stdout, "Oracle table: %d states from %s\n", oracle->K, bench.table);
	}

	/* prior type */
	sscanf(args[9], "%s", prior_type);
	sscanf(args[10], "%s", ndg_file);
	sscanf(args[11], "%lf", &ndg_p_strength);

	if(strcmp(prior_type, "normal") == 0)
	{
		/* N(0, diag(100)) -- variance = 100 per dimension. Matches the
		   prior_sd = c(10, 10) used by 01_find_map.R and
		   02_find_mass_matrix.R, and the Caimo-Friel default used by the
		   two Kapferer studies. */
		prior = prior_create_normal(0.0, 0.0, 100.0, 100.0);
		fprintf(stdout, "Prior: Normal(0, diag(100))\n");
	}
	else if(strcmp(prior_type, "uniform") == 0)
	{
		/* Uniform on [-4, 2] x [-0.05, 1] */
		prior = prior_create_uniform(-4.0, 2.0, -0.05, 1.0);
		fprintf(stdout, "Prior: Uniform([-4,2] x [-0.05,1])\n");
	}
	else if(strcmp(prior_type, "ndg") == 0 && bench.ndg_exact)
	{
		/* benchmark (ndg=exact): the exact prior p * log a_C(theta),
		   by enumeration over the oracle table */
		prior = prior_create_ndg_exact(oracle, ndg_p_strength);
		if(!prior)
		{
			fprintf(stderr, "ERROR: Failed to create the exact NDG prior (p=%g)\n", ndg_p_strength);
			oracle_free(oracle);
			bench_free(&bench);
			destroyGRAPH(graph_orig);
			free(theta_cur);
			return EXIT_FAILURE;
		}
		fprintf(stdout, "Prior: NDG exact (p=%g), table %s\n", ndg_p_strength, bench.table);
	}
	else if(strcmp(prior_type, "ndg") == 0)
	{
		/* Integer bounding box for (s1 = edges, s2 = 2-stars) on an
		   n-node undirected graph:
		     s1_max = n*(n-1)/2
		     s2_max = n*(n-1)*(n-2)/2
		   Derived solely from the graph size -- no ground-truth info. */
		int nn     = graph_orig->nnodes;
		int s1_max = nn * (nn - 1) / 2;
		int s2_max = nn * (nn - 1) * (nn - 2) / 2;

		prior = prior_create_ndg(s1_max, s2_max, ndg_p_strength);
		if(!prior)
		{
			fprintf(stderr, "ERROR: Failed to create NDG prior (bbox=[0,%d]x[0,%d], p=%g)\n",
			        s1_max, s2_max, ndg_p_strength);
			destroyGRAPH(graph_orig);
			free(theta_cur);
			return EXIT_FAILURE;
		}
		if(bench.hull_frozen)
		{
			/* benchmark (hull=frozen): hull built once from hull_file, never grown */
			if(prior_ndg_freeze_hull(prior, bench.hull_file) != 0)
			{
				fprintf(stderr, "ERROR: Failed to build the frozen NDG hull from %s\n", bench.hull_file);
				prior_destroy(prior);
				oracle_free(oracle);
				bench_free(&bench);
				destroyGRAPH(graph_orig);
				free(theta_cur);
				return EXIT_FAILURE;
			}
			fprintf(stdout, "Prior: NDG frozen hull (p=%g), hull from %s\n",
			        ndg_p_strength, bench.hull_file);
		}
		else if(strcmp(ndg_file, "none") != 0)
		{
			if(prior_ndg_warm_start(prior, ndg_file) != 0)
			{
				fprintf(stderr, "ERROR: Failed to warm-start NDG prior from %s\n", ndg_file);
				prior_destroy(prior);
				destroyGRAPH(graph_orig);
				free(theta_cur);
				return EXIT_FAILURE;
			}
			fprintf(stdout, "Prior: NDG adaptive (p=%g), warm-start from %s\n",
			        ndg_p_strength, ndg_file);
		}
		else
		{
			fprintf(stdout, "Prior: NDG adaptive (p=%g), no warm-start\n",
			        ndg_p_strength);
		}
	}
	else
	{
		fprintf(stderr, "ERROR: Unsupported prior type: %s (use normal, uniform, or ndg)\n", prior_type);
		destroyGRAPH(graph_orig);
		free(theta_cur);
		return EXIT_FAILURE;
	}

	/* seed */
	sscanf(args[12], "%zu", &rng_seed);

	/* filenames */
	sscanf(args[13], "%s", results_filename);
	sscanf(args[14], "%s", log_filename);
	sscanf(args[15], "%s", time_filename);

	/* target accept rate (delta for Nesterov dual-averaging eps tuning) */
	sscanf(args[16], "%lf", &target_accept);

	/* run the hmc algorithm */
	sscanf(args[18],"%s", inputline);
	if(strcmp(inputline, "yes") == 0)
	{
		/* Algorithm clear to run */

		/* allocate and seed the random number generator */
		main_rng = gsl_rng_alloc(gsl_rng_mt19937);
		gsl_rng_set(main_rng, rng_seed);

		/* setup sampler and attach graph */
		tntsampler = tnt_create2(grad_burnin, grad_ndraws, grad_gap, main_rng);
		tnt_attach2(tntsampler, graph_orig, model_string, tntp);

		/* benchmark options; all zero (the original sampler) without flags */
		memset(&hopts, 0, sizeof(hopts));
		hopts.fixed_tuning = bench.fixed_tuning;
		hopts.aux_oracle   = bench.aux_exact ? oracle : NULL;
		hopts.dump_at      = bench.dump_at;
		hopts.n_dump       = bench.n_dump;
		hopts.dump_prefix  = bench.dump_prefix;
		hopts.summary      = bench.any ? bench.summary : NULL;

		/* run the hmc */
		hmc_algorithm_massmatrix(main_iters, tntsampler, theta_cur, nfrogs, hmc_eps, target_accept, corr_type, endterms, prior, results_filename, log_filename, time_filename, main_rng, &hopts);

		tnt_detach2(tntsampler);
		tnt_destroy2(tntsampler);
		gsl_rng_free(main_rng);
	}
	else
	{
		printf("Algorithm not run\n");
	}

	free(theta_cur);
	prior_destroy(prior);
	destroyGRAPH(graph_orig);
	oracle_free(oracle);
	bench_free(&bench);

	return EXIT_SUCCESS;
}
