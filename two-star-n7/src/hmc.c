#include "hmc.h"
#include "oracle.h"
#include <stdio.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>
#include <math.h>
#include <time.h>

#define INF 1.0/0.0
#define NINF -1.0/0.0

/*
	automatic tuning of the hmc stepsize
	adj = 1/(nprops^phi)
	sigma(t) = sigma(t-1)*exp(adj*(current_accept - target_accept))
*/
double hmc_autotune(double current_eps, double target_accept, size_t naccepts, size_t nprops, double phi)
{
	double new_eps;
	double current_accept = (double)naccepts/(double)nprops;
	double adj = (1.0/pow((double)nprops,phi));
	new_eps = current_eps*exp(adj*(current_accept-target_accept));

	return new_eps;
}

double hmc_autotune2(double *Hbar, double *logepsbar, double delta, double logalpha, double m, double mu, double t0, double kappa, double lambda)
{
	double alpha = (logalpha >= 0.0) ? 1 : exp(logalpha);
	double logeps;

	*Hbar = (1.0 - 1.0/(m+t0))*(*Hbar) + (1.0/(m+t0))*(delta - alpha);
	logeps = mu - (sqrt(m)/lambda)*(*Hbar);
	*logepsbar = pow(m, -kappa)*logeps + (1.0 - pow(m, -kappa))*(*logepsbar);

	return logeps;
}

double hmc_autotune3(double current_eps, double target_accept, double logalpha, size_t nprops, double phi)
{
	double new_eps;
	double adj = pow((double)nprops,-phi);
	double alpha = (logalpha >= 0.0) ? 1.0 : exp(logalpha);
	new_eps = current_eps*exp(adj*(alpha-target_accept));

	return new_eps;
}

/* convert a timespec to a number of seconds */
static double get_time_seconds(struct timespec* ts)
{
    return (double)ts->tv_sec + (double)ts->tv_nsec/1000000000.0;
}

/* add numbers safely log scale */
/* checked 15/10/2016 */
double logaddexp(double x, double y)
{
	/* 	if x is max and y is min
			log(exp(x) + exp(y)) = log(exp(x)(1 + exp(y-x))) = x + log(1+exp(y-x) */

	return (x > y) ? (x + log1p(exp(y-x))) : (y + log1p(exp(x-y)));
}

/* get the hmc acceptance ratio
   log_prior_ratio is supplied by the caller. For NDG this is typically
   log_p_new_cache - log_p_cur_cache, each computed against a pool that
   was freshly set at the corresponding leapfrog node (minimum-variance
   IS estimate). For Normal/Uniform it's just prior_log_ratio. */
double get_logalphahmc_massmatrix(SAMPLER2 *sampler, double *theta, double *evol_theta, double *p, double *evol_p, double *Minv, double logzratio, double log_prior_ratio)
{
	double logalphahmc = 0.0;
	double logmomentumratio;
	size_t d;

	for(d = 0; d < sampler->nstats; ++d)
	{
		logalphahmc += (evol_theta[d]-theta[d])*(sampler->stats_orig[d]); 										/* likelihood ratio */
	}

	/* prior ratio (precomputed by caller) */
	logalphahmc += log_prior_ratio;

	logmomentumratio = Minv[0]*(p[0]*p[0] - evol_p[0]*evol_p[0]) + Minv[3]*(p[1]*p[1] - evol_p[1]*evol_p[1]) + (Minv[1]+Minv[2])*(p[0]*p[1] - evol_p[0]*evol_p[1]);
	logmomentumratio *= 0.5;

	logalphahmc += logmomentumratio;

	logalphahmc += logzratio;

	return logalphahmc;
}

/* get the logzratio */
/* partially checked */
double get_log_zratio(SAMPLER2 *sampler, double *theta_denom, double *theta_numer)
{
	double log_zratio;
	size_t d;

	if(sampler->ndraws == 1)
	{
		log_zratio = 0.0;
		for(d = 0; d < sampler->nstats; ++d)
			log_zratio += (theta_numer[d] - theta_denom[d])*sampler->samp_stats[0][d];
	}
	else
	{
		size_t i;
		double temp;
		log_zratio = NINF;

		for(i = 0; i < sampler->ndraws; ++i)
		{
			temp = 0.0;
			for(d = 0; d < sampler->nstats; ++d)
			{
				temp += (theta_numer[d] - theta_denom[d])*sampler->samp_stats[i][d];
			}
			log_zratio = logaddexp(log_zratio, temp);
		}

		log_zratio -= log((double)sampler->ndraws);
		//log_zratio -= log((double)sampler->ndraws -1000.0);

	}

	return log_zratio;
}

/* get the logzratio */
/* partially checked */
double get_log_zratio_end(SAMPLER2 *sampler, double *theta_denom, double *theta_numer, size_t nterms)
{
	double log_zratio;
	size_t d;

	if(sampler->ndraws == 1)
	{
		log_zratio = 0.0;
		for(d = 0; d < sampler->nstats; ++d)
			log_zratio += (theta_numer[d] - theta_denom[d])*sampler->samp_stats[0][d];
	}
	else
	{
		size_t i;
		double temp;
		log_zratio = NINF;

		for(i = 0; i < sampler->ndraws; ++i)
		{
			if(i < (sampler->ndraws - nterms))
			{
				continue;
			}

			temp = 0.0;
			for(d = 0; d < sampler->nstats; ++d)
			{
				temp += (theta_numer[d] - theta_denom[d])*sampler->samp_stats[i][d];
			}
			log_zratio = logaddexp(log_zratio, temp);
		}

		log_zratio -= log((double)nterms);

	}

	return log_zratio;
}

/* get the loggrad at theta */
void get_loggrad(SAMPLER2 *sampler, double *theta, PRIOR *prior, double *loggrad)
{
	size_t d;
	double prior_grad[2] = {0.0, 0.0};
	prior_log_gradient(prior, theta, prior_grad);

	if(sampler->ndraws == 1)
	{
		for(d = 0; d < sampler->nstats; ++d)
			loggrad[d] = (double)sampler->stats_orig[d] - (double)sampler->samp_stats[0][d] + prior_grad[d];
	}
	else
	{
		size_t i;

		for(d = 0; d < sampler->nstats; ++d)
		{
			loggrad[d] = 0.0;
			for(i = 0; i < sampler->ndraws; ++i)
			{
				loggrad[d] -= (double)sampler->samp_stats[i][d];
			}
			loggrad[d] /= (double)sampler->ndraws;
			loggrad[d] += (double)sampler->stats_orig[d];
			loggrad[d] += prior_grad[d];
		}
	}

	return;
}

/* do cholesky decomposition */
int local_cholesky_decomp(gsl_matrix * A)
{
  const size_t M = A->size1;

  size_t j;

  for (j = 0; j < M; ++j)
  {
    double ajj;
    gsl_vector_view v = gsl_matrix_subcolumn(A, j, j, M - j); /* A(j:n,j) */

    if (j > 0)
    {
      gsl_vector_view w = gsl_matrix_subrow(A, j, 0, j);           /* A(j,1:j-1)^T */
      gsl_matrix_view m = gsl_matrix_submatrix(A, j, 0, M - j, j); /* A(j:n,1:j-1) */

      gsl_blas_dgemv(CblasNoTrans, -1.0, &m.matrix, &w.vector, 1.0, &v.vector);
    }

    ajj = gsl_matrix_get(A, j, j);

    if (ajj <= 0.0)
    {
      GSL_ERROR("matrix is not positive definite", GSL_EDOM);
    }

    ajj = sqrt(ajj);
    gsl_vector_scale(&v.vector, 1.0 / ajj);
  }

	return GSL_SUCCESS;
}

int local_ran_mvgaussian(const gsl_rng * r, const gsl_vector * mu, const gsl_matrix * L, gsl_vector * result)
{
  const size_t M = L->size1;

  size_t i;

  for (i = 0; i < M; ++i)
    gsl_vector_set(result, i, gsl_ran_ugaussian(r));

  gsl_blas_dtrmv(CblasLower, CblasNoTrans, CblasNonUnit, L, result);
  gsl_vector_add(result, mu);

  return GSL_SUCCESS;
}

/*
	Auxiliary statistics at theta: the TNT sampler started from the
	observed graph (production), or exact iid draws from the enumeration
	oracle (benchmark, aux=exact). Either way they land in
	sampler->samp_stats[0..ndraws-1], which the gradient, the Z-ratio
	and the NDG pool read unchanged.
*/
static void aux_draw(SAMPLER2 *sampler, double *theta, const HMC_OPTS *opts)
{
	if(opts != NULL && opts->aux_oracle != NULL)
		oracle_draw(opts->aux_oracle, theta, sampler->ndraws, sampler->samprng, sampler->samp_stats);
	else
		tnt_run2(sampler, theta);
}

/* Reset the TNT chain to the observed graph; exact draws leave nothing to reset. */
static void aux_restore(SAMPLER2 *sampler, const HMC_OPTS *opts)
{
	if(opts != NULL && opts->aux_oracle != NULL)
		return;
	tnt_restore(sampler);
}

void hmc_algorithm_massmatrix(size_t iterations, SAMPLER2 *sampler, double *theta_cur, size_t nfrogs, double hmc_eps, double target_accept, size_t corr_type, size_t endterms, PRIOR *prior, char *results_filename, char *log_filename, char *time_filename, gsl_rng *rng, const HMC_OPTS *opts)
{
	size_t i;	/* main loop */
	size_t f;	/* frog loop */
	size_t d;	/* stats dim */
	size_t accept_count = 0;
	double logzratio;
	double *p, *evol_p, *evol_theta, *evol_theta_lag, *loggrad;
	double hmc_halfeps = 0.5*hmc_eps;
	double logalphahmc = 0.0;
	double time_temp;
	double clock = 0.0;

	/* benchmark: eps= and L= fix the step size and trajectory length from
	   iteration 0, so both dual-averaging blocks below are skipped */
	int fixed_tuning = (opts != NULL && opts->fixed_tuning);

	/* open the results file */
	FILE *results_file = fopen(results_filename, "w+");
	if(results_file == NULL) { fprintf(stderr, "ERROR: could not open results file\n"); return; }

	/* open the log file */
	FILE *log_file = fopen(log_filename, "w+");
	if(log_file == NULL) { fprintf(stderr, "ERROR: could not open log file\n"); return; }

	/* open the time file */
	FILE *time_file = fopen(time_filename, "w+");
	if(time_file == NULL) { fprintf(stderr, "ERROR: could not open time file\n"); return; }

	/* create the hmc variables */
	p = malloc(sampler->nstats*sizeof(double));
	evol_p = malloc(sampler->nstats*sizeof(double));
	evol_theta = malloc(sampler->nstats*sizeof(double));
	evol_theta_lag = malloc(sampler->nstats*sizeof(double));
	loggrad = malloc(sampler->nstats*sizeof(double));

	/* Scratch buffers for handing the IS pool (adaptive NDG prior) from
	   the TNT sampler's samp_stats[][] matrix to prior_ndg_set_pool.
	   Allocated once, reused at every tnt_run2 site. For non-NDG priors
	   prior_ndg_set_pool is a no-op but we still populate and pass the
	   arrays so the control flow stays uniform. */
	int *pool_s1 = malloc(sampler->ndraws * sizeof(int));
	int *pool_s2 = malloc(sampler->ndraws * sizeof(int));

	/* Cached log-prior evaluations for the accept/reject step.
	     log_p_cur_cache is computed right after the very first tnt_run2
	     of each iteration, when the IS pool is fresh at theta_cur.
	     log_p_new_cache is computed right after the final tnt_run2, when
	     the pool is fresh at the trajectory endpoint (theta_new).
	   For NDG this gives the minimum-variance IS estimate (weights == 1
	   at each endpoint). For Normal/Uniform prior_log_density is a cheap
	   closed form and the caching is harmless. */
	double log_p_cur_cache = 0.0;
	double log_p_new_cache = 0.0;

	/* adaptive tune 2 */
	double Hbar = 0.0;
	double t0 = 10.0;
	double kappa = 0.75;
	double lambda = 0.05;
	double logepsbar = log(1.0);
	double mu = log(10.0*hmc_eps);
	double int_time = 1.68291413922398;

	/* setup mass matrix -- g7 network (7 nodes, edges+kstar(2) model) */
	double M[4] = {26.020460921843735,108.351743486973660,108.351743486973660,492.502589178357425};
	
	fprintf(stdout,"M: %.15lf %.15lf %.15lf %.15lf\n", M[0], M[1], M[2], M[3]);
	double Minv[4] = {0.0};
	double detM = M[0]*M[3] - M[1]*M[2];
	Minv[0] = M[3]/detM;
	Minv[1] = -M[1]/detM;
	Minv[2] = -M[2]/detM;
	Minv[3] = M[0]/detM;
	
	gsl_matrix_view M_gsl = gsl_matrix_view_array(M, 2, 2);
	local_cholesky_decomp(&M_gsl.matrix);
	gsl_vector *p_gsl = gsl_vector_calloc(2);
	gsl_vector *mu_vec = gsl_vector_calloc(2);

	/* print boilerplate to log file and results file */
	fprintf(log_file,"HMC Algorithm for ERGM\n");
	fprintf(log_file,"results_file: %s\n", results_filename);
	fprintf(log_file,"nnodes: %zu\n", sampler->graph_orig->nnodes);
	fprintf(log_file,"iterations: %zu\n", iterations);
	fprintf(log_file,"grad_burnin: %zu\n", sampler->burnin);
	fprintf(log_file,"grad_ndraws: %zu\n", sampler->ndraws);
	fprintf(log_file,"grad_gap: %zu\n", sampler->gap);
	fprintf(log_file,"M: %.15lf %.15lf %.15lf %.15lf\n", M[0], M[1], M[2], M[3]);
	fprintf(log_file,"Minv: %.15lf %.15lf %.15lf %.15lf\n", Minv[0], Minv[1], Minv[2], Minv[3]);
	fprintf(log_file,"z_z'_correction: %zu\n", corr_type);
	if(opts != NULL && opts->summary != NULL)
		fprintf(log_file,"options: %s\n", opts->summary);
	fprintf(results_file,"theta_edge theta_2star\n");
	fprintf(time_file,"iteration time_seconds\n");

	fprintf(stdout,"M: %.15lf %.15lf %.15lf %.15lf\n", M[0], M[1], M[2], M[3]);

	/* create and start the timer */
  struct timespec start;
  struct timespec end;
	clock_gettime(CLOCK_MONOTONIC_RAW, &start);
	
	/* main hmc loop */
	for(i = 0; i < iterations; ++i)
	{
		logzratio = 0.0;

		/* generate new momentum variables and set evolved theta and lagged back to current point */
		local_ran_mvgaussian(rng, mu_vec, &M_gsl.matrix, p_gsl);
		for(d = 0; d < sampler->nstats; ++d)
		{
			evol_theta[d] = theta_cur[d]; 
			evol_theta_lag[d] = theta_cur[d];
			//p[d] = gsl_ran_gaussian_ziggurat(rng, momen_sd[d]);
			p[d] = gsl_vector_get(p_gsl,d);
			evol_p[d] = p[d];
		}

		/* get the gradient at evol_theta (== theta_cur at iteration start) */
		aux_draw(sampler, evol_theta, opts);

		/* Refresh the NDG IS pool at evol_theta = theta_cur, and cache
		   log p(theta_cur) while the pool is fresh at this point. */
		{
			size_t j;
			for(j = 0; j < sampler->ndraws; ++j)
			{
				pool_s1[j] = (int)sampler->samp_stats[j][0];
				pool_s2[j] = (int)sampler->samp_stats[j][1];
			}
			prior_ndg_set_pool(prior, pool_s1, pool_s2, (int)sampler->ndraws, evol_theta);
			log_p_cur_cache = prior_log_density(prior, evol_theta);
		}

		get_loggrad(sampler, evol_theta, prior, loggrad);
		aux_restore(sampler, opts);

		/* evolve p forward half a step */
		for(d = 0; d < sampler->nstats; ++d)
			evol_p[d] += hmc_halfeps*loggrad[d];

		/* leap frogs */
		for(f = 0; f < (nfrogs-1); ++f)
		{
			/* step theta forward one full step */
			evol_theta[0] += hmc_eps*(Minv[0]*evol_p[0] + Minv[1]*evol_p[1]);
			evol_theta[1] += hmc_eps*(Minv[2]*evol_p[0] + Minv[3]*evol_p[1]);

			/* get the gradient at evol_theta */
			aux_draw(sampler, evol_theta, opts);

			/* Refresh the NDG IS pool at this leapfrog node. The hull
			   absorbs every sample cumulatively; the pool is replaced
			   wholesale. */
			{
				size_t j;
				for(j = 0; j < sampler->ndraws; ++j)
				{
					pool_s1[j] = (int)sampler->samp_stats[j][0];
					pool_s2[j] = (int)sampler->samp_stats[j][1];
				}
				prior_ndg_set_pool(prior, pool_s1, pool_s2, (int)sampler->ndraws, evol_theta);
			}

			get_loggrad(sampler, evol_theta, prior, loggrad);

			/* add the logzratio contribution */
			if(corr_type == 3)
			{
				logzratio += get_log_zratio(sampler, evol_theta, evol_theta_lag);
			}

			/* restore the sampler back to observed graph */
			aux_restore(sampler, opts);

			/* step p forward one full step */
			for(d = 0; d < sampler->nstats; ++d)
			{
				evol_p[d] += hmc_eps*loggrad[d];
			}

			/* update the lagged values */
			for(d = 0; d < sampler->nstats; ++d)
				evol_theta_lag[d] = evol_theta[d];

		}/* end leapfrog loop */

		/* step theta forward one final full step */
		evol_theta[0] += hmc_eps*(Minv[0]*evol_p[0] + Minv[1]*evol_p[1]);
		evol_theta[1] += hmc_eps*(Minv[2]*evol_p[0] + Minv[3]*evol_p[1]);

		/* get the gradient at evol_theta (trajectory endpoint == theta_new) */
		aux_draw(sampler, evol_theta, opts);

		/* Refresh the NDG IS pool at the trajectory endpoint and cache
		   log p(theta_new) while the pool is fresh at this point. */
		{
			size_t j;
			for(j = 0; j < sampler->ndraws; ++j)
			{
				pool_s1[j] = (int)sampler->samp_stats[j][0];
				pool_s2[j] = (int)sampler->samp_stats[j][1];
			}
			prior_ndg_set_pool(prior, pool_s1, pool_s2, (int)sampler->ndraws, evol_theta);
			log_p_new_cache = prior_log_density(prior, evol_theta);
		}

		get_loggrad(sampler, evol_theta, prior, loggrad);

		/* add the logzratio contribution */
		if(corr_type == 2)
		{
			//logzratio = get_log_zratio(sampler, evol_theta, theta_cur);
			logzratio = get_log_zratio_end(sampler, evol_theta, theta_cur, endterms);
		}
		else if(corr_type == 3)
		{
			logzratio += get_log_zratio(sampler, evol_theta, evol_theta_lag);
		}

		/* restore the sampler back to observed graph */			
		aux_restore(sampler, opts);

		/* evolve p forward half a step */
		for(d = 0; d < sampler->nstats; ++d)
			evol_p[d] += hmc_halfeps*loggrad[d];

		/* get the hmc acceptance ratio.
		   log_prior_ratio uses the two cached evaluations, each taken
		   when the IS pool was fresh at the corresponding leapfrog node
		   (theta_cur for log_p_cur_cache, theta_new for log_p_new_cache).
		   For Normal/Uniform priors these are just the closed-form log
		   densities and the cache is irrelevant. */
		double log_prior_ratio = log_p_new_cache - log_p_cur_cache;
		logalphahmc = get_logalphahmc_massmatrix(sampler, theta_cur, evol_theta, p, evol_p, Minv, logzratio, log_prior_ratio);

		/* calculate the log acceptance probability */
		if(logalphahmc >= 0.0 || log(gsl_rng_uniform_pos(rng)) < logalphahmc)
		{
			for(d = 0; d < sampler->nstats; ++d)
				theta_cur[d] = evol_theta[d];
			++accept_count;
		}

		/* adaptively tune the stepsize */	
		if(i < 1000)
		{
			//hmc_eps = hmc_autotune(hmc_eps, 0.651, accept_count, i+1, 1.00);
			//nfrogs = (size_t) (int_time/hmc_eps);
			//if(nfrogs == 0) nfrogs=1;
			//hmc_eps = hmc_autotune3(hmc_eps, 0.80, logalphahmc, i+1, 1.00);
			//hmc_halfeps = 0.5*hmc_eps;
		}
		

		/* adaptively tune the stepsize */
		if(!fixed_tuning && i < 1000)
		{
			hmc_eps = exp(hmc_autotune2(&Hbar, &logepsbar, target_accept, logalphahmc, 1.0+i, mu, t0, kappa, lambda));
			hmc_halfeps = 0.5*hmc_eps;
			nfrogs = (size_t) (int_time/hmc_eps);
			if(nfrogs == 0) nfrogs=1;
			if(nfrogs > 50) { nfrogs = 50; hmc_eps = int_time/50.0; hmc_halfeps = 0.5*hmc_eps; }
			fprintf(stdout, "%zu eps: %.15lf epsbar: %.15lf nfrogs: %zu (%zu) theta: %.15lf %.15lf\n",i, hmc_eps, exp(logepsbar), nfrogs, (size_t)(int_time/exp(logepsbar)), theta_cur[0], theta_cur[1]);
		}
		if(!fixed_tuning && i == 1000)
		{
			hmc_eps = exp(logepsbar);
			hmc_halfeps = 0.5*hmc_eps;
			nfrogs = (size_t) (int_time/hmc_eps);
			if(nfrogs == 0) nfrogs=1;
			if(nfrogs > 50) { nfrogs = 50; hmc_eps = int_time/50.0; hmc_halfeps = 0.5*hmc_eps; }
			fprintf(stdout, "%zu eps: %.15lf epsbar: %.15lf nfrogs: %zu theta: %.15lf %.15lf\n",i, hmc_eps, hmc_eps, nfrogs, theta_cur[0], theta_cur[1]);
		}
		if(fixed_tuning && i == 1000)
		{
			/* same line as above, so parse_stdout() in the R scripts records the fixed eps and L */
			fprintf(stdout, "%zu eps: %.15lf epsbar: %.15lf nfrogs: %zu theta: %.15lf %.15lf\n",i, hmc_eps, hmc_eps, nfrogs, theta_cur[0], theta_cur[1]);
		}

		fprintf(results_file, "%+.16lf %+.16lf\n", theta_cur[0], theta_cur[1]);
		fflush(results_file);

		/* benchmark: dump the NDG hull after iteration i (hull_dump_at=) */
		if(opts != NULL && opts->n_dump > 0)
		{
			size_t k;
			for(k = 0; k < opts->n_dump; ++k)
			{
				if(opts->dump_at[k] == i)
				{
					char dump_path[4096];
					snprintf(dump_path, sizeof(dump_path), "%s%zu.txt", opts->dump_prefix, i);
					prior_ndg_dump_hull(prior, dump_path);
					break;
				}
			}
		}

		/* stop the code every 1000th iteration and log the time */
		if((i % 100) == 0)
		{
			clock_gettime(CLOCK_MONOTONIC_RAW, &end);
			time_temp = get_time_seconds(&end) - get_time_seconds(&start);
			clock += time_temp;
			fprintf(time_file,"%zu %.16lf\n", i, clock);
			fprintf(stdout, "stepsize %.15lf halfstepsize %.15lf L %zu\n", hmc_eps, hmc_halfeps, nfrogs);
			clock_gettime(CLOCK_MONOTONIC_RAW, &start);
		}
	}

	/* stop the timer */
	clock_gettime(CLOCK_MONOTONIC_RAW, &end);
	time_temp = get_time_seconds(&end) - get_time_seconds(&start);
	clock += time_temp;

	fprintf(log_file, "accepted: %zu out of %zu (%.3lf %%)\n", accept_count, iterations, (100.0*accept_count)/(double)iterations);
	fprintf(log_file, "time_(seconds): %.15lf\n", clock);

	free(p);
	free(evol_p);
	free(evol_theta);
	free(evol_theta_lag);
	free(loggrad);
	free(pool_s1);
	free(pool_s2);

	fclose(results_file);
	fclose(log_file);
	fclose(time_file);

	gsl_vector_free(p_gsl);
	gsl_vector_free(mu_vec);

	return;
}
