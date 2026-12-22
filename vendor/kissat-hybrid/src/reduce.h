#ifndef _reduce_h_INCLUDED
#define _reduce_h_INCLUDED

#include <stdbool.h>

struct kissat;

bool kissat_reducing (struct kissat *);
int kissat_reduce (struct kissat *);
void kissat_config_knee (struct kissat *, bool enable, double base,
                         double step, double max_lambda);

#endif
