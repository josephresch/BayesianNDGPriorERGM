/*
	hmc.h
	Hamiltonian Monte Carlo for ERGM
*/

#include <gsl/gsl_rng.h>									/* for rng */
#include "graph_2410.h"			/* graph object */
#include "prior.h"				/* prior distributions */
#include <stdlib.h>												/* for size_t */

struct oracle;   /* oracle.h */

/*
	Opt-in benchmark options (../benchmark/PLAN.md, section 4), set from
	key=value flags in hmc_driver.c. An all-zero HMC_OPTS, or NULL,
	reproduces the original sampler exactly.
*/
typedef struct hmc_opts {
	int            fixed_tuning;  /* eps=, L=: hmc_eps and nfrogs stay as passed; no dual averaging */
	struct oracle *aux_oracle;    /* aux=exact: exact iid auxiliary draws replace the TNT sampler  */
	const size_t  *dump_at;       /* hull_dump_at=: dump the NDG hull after these iterations       */
	size_t         n_dump;
	const char    *dump_prefix;   /* hull_dump_prefix=: dump file is <dump_prefix><iteration>.txt  */
	const char    *summary;       /* written to the log as "options: <summary>" when non-NULL      */
} HMC_OPTS;

void hmc_algorithm_massmatrix(size_t iterations, SAMPLER2 *sampler, double *theta_cur, size_t nfrogs, double hmc_eps, double target_accept, size_t corr_type, size_t endterms, PRIOR *prior, char *results_filename, char *log_filename, char *time_filename, gsl_rng *rng, const HMC_OPTS *opts);
