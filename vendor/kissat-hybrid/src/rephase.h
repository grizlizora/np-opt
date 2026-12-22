#ifndef _rephase_h_INCLUDED
#define _rephase_h_INCLUDED

#include <stdbool.h>

struct kissat;

bool kissat_rephasing (struct kissat *);
void kissat_rephase (struct kissat *);
void kissat_load_phase_file (struct kissat *, const char *path);
void kissat_set_oracle_phases (struct kissat *, const signed char *phases, unsigned n_vars);
void kissat_set_kuramoto_rephase (struct kissat *, bool enable);

#endif
