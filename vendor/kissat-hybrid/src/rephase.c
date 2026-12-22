#include "rephase.h"
#include "backtrack.h"
#include "clause.h"
#include "decide.h"
#include "flags.h"
#include "heap.h"
#include "import.h"
#include "internal.h"
#include "logging.h"
#include "print.h"
#include "report.h"
#include "terminate.h"
#include "walk.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void kissat_set_kuramoto_rephase (kissat *solver, bool enable) {
  solver->kuramoto_rephase_enabled = enable;
}

void kissat_load_phase_file (kissat *solver, const char *path) {
  if (solver->oracle_phases) {
    free (solver->oracle_phases);
    solver->oracle_phases = 0;
    solver->oracle_phases_vars = 0;
  }
  if (!path || !VARS)
    return;
  FILE *fp = fopen (path, "r");
  if (!fp)
    return;
  solver->oracle_phases = (value *) calloc (VARS, sizeof (value));
  if (!solver->oracle_phases) {
    fclose (fp);
    return;
  }
  solver->oracle_phases_vars = VARS;
  const size_t n_imp = SIZE_STACK (solver->import);
  int v = 0;
  unsigned idx = 0;
  while (fscanf (fp, "%d", &v) == 1) {
    const unsigned eidx = ++idx;
    if (eidx >= n_imp)
      break;
    const import *imp = &PEEK_STACK (solver->import, eidx);
    if (!imp->imported || imp->eliminated || imp->extension)
      continue;
    const unsigned iidx = IDX (imp->lit);
    if (iidx >= VARS)
      continue;
    value ph = (v >= 0) ? 1 : -1;
    if (NEGATED (imp->lit))
      ph = -ph;
    solver->oracle_phases[iidx] = ph;
    solver->phases.saved[iidx] = ph;
    solver->phases.target[iidx] = ph;
  }
  fclose (fp);
}

void kissat_set_oracle_phases (kissat *solver, const signed char *phases,
                               unsigned n_vars) {
  if (solver->oracle_phases) {
    free (solver->oracle_phases);
    solver->oracle_phases = 0;
    solver->oracle_phases_vars = 0;
  }
  if (!phases || !n_vars || !VARS)
    return;
  solver->oracle_phases = (value *) calloc (VARS, sizeof (value));
  if (!solver->oracle_phases)
    return;
  solver->oracle_phases_vars = VARS;
  const size_t n_imp = SIZE_STACK (solver->import);
  for (unsigned idx = 0; idx < n_vars; idx++) {
    const unsigned eidx = idx + 1;
    if (eidx >= n_imp)
      break;
    const import *imp = &PEEK_STACK (solver->import, eidx);
    if (!imp->imported || imp->eliminated || imp->extension)
      continue;
    const unsigned iidx = IDX (imp->lit);
    if (iidx >= VARS)
      continue;
    value ph = (phases[idx] >= 0) ? 1 : -1;
    if (NEGATED (imp->lit))
      ph = -ph;
    solver->oracle_phases[iidx] = ph;
    solver->phases.saved[iidx] = ph;
    solver->phases.target[iidx] = ph;
  }
}

static char rephase_oracle (kissat *solver) {
  if (!solver->oracle_phases || solver->oracle_phases_vars < VARS)
    return 'B';
  for (unsigned i = 0; i < VARS; i++) {
    if (solver->oracle_phases[i])
      solver->phases.saved[i] = solver->oracle_phases[i];
  }
  INC (rephased_best);
  return 'B';
}

static void rephase_kuramoto_active_core (kissat *solver) {
  if (!solver->kuramoto_rephase_enabled || VARS < 8)
    return;
  unsigned top_var[64];
  double top_sc[64];
  unsigned k = 0;
  for (unsigned idx = 0; idx < VARS; idx++) {
    if (!ACTIVE (idx) || solver->values[LIT (idx)])
      continue;
    double sc = kissat_get_heap_score (SCORES, idx);
    if (k < 64) {
      top_var[k] = idx;
      top_sc[k] = sc;
      k++;
    } else {
      unsigned min_i = 0;
      for (unsigned j = 1; j < 64; j++)
        if (top_sc[j] < top_sc[min_i])
          min_i = j;
      if (sc > top_sc[min_i]) {
        top_var[min_i] = idx;
        top_sc[min_i] = sc;
      }
    }
  }
  if (k < 4)
    return;
  signed char *slot = (signed char *) malloc (VARS * sizeof (signed char));
  if (!slot)
    return;
  memset (slot, -1, VARS * sizeof (signed char));
  for (unsigned a = 0; a < k; a++)
    slot[top_var[a]] = (signed char) a;

  double J[64][64], h[64], deg[64];
  memset (J, 0, sizeof J);
  memset (h, 0, sizeof h);
  memset (deg, 0, sizeof deg);

  if (!EMPTY_STACK (solver->arena)) {
    ward *arena = BEGIN_STACK (solver->arena);
    clause *c = (clause *) arena;
    const clause *const end = (const clause *) END_STACK (solver->arena);
    unsigned scanned = 0;
    while (c < end && scanned < 4096) {
      if (!c->garbage && c->size >= 2 && c->size <= 8) {
        unsigned ca[8];
        double cs[8];
        unsigned cnt = 0;
        for (unsigned li = 0; li < c->size && cnt < 8; li++) {
          unsigned lit = c->lits[li];
          unsigned v = IDX (lit);
          if (v < VARS && slot[v] >= 0) {
            ca[cnt] = (unsigned) slot[v];
            cs[cnt] = NEGATED (lit) ? -1.0 : 1.0;
            cnt++;
          }
        }
        if (cnt >= 2) {
          double w = (c->redundant && c->glue <= 4)
                         ? (1.5 / (double) c->size)
                         : (1.0 / (double) c->size);
          for (unsigned p = 0; p < cnt; p++) {
            h[ca[p]] += w * cs[p];
            for (unsigned q = p + 1; q < cnt; q++) {
              double coup = w * cs[p] * cs[q];
              J[ca[p]][ca[q]] += coup;
              J[ca[q]][ca[p]] += coup;
              deg[ca[p]] += w;
              deg[ca[q]] += w;
            }
          }
        }
      }
      c = kissat_next_clause (c);
      scanned++;
    }
  }
  free (slot);

  double theta[64];
  const uint64_t rcnt = GET (rephased);
  for (unsigned a = 0; a < k; a++) {
    value sv = solver->phases.saved[top_var[a]];
    double base = (sv >= 0) ? 0.0 : 3.141592653589793;
    double jit = 0.22 * sin ((double) (rcnt * 17 + a * 31 + 1));
    theta[a] = base + jit;
  }
  for (int step = 0; step < 15; step++) {
    double dth[64];
    for (unsigned a = 0; a < k; a++) {
      double inv_d = 1.0 / (deg[a] + 1.0);
      double f = -(h[a] * inv_d) * sin (theta[a]) - 0.25 * sin (2.0 * theta[a]);
      for (unsigned b = 0; b < k; b++) {
        if (b != a && J[a][b] != 0.0)
          f += (J[a][b] * inv_d) * sin (theta[a] - theta[b]);
      }
      dth[a] = 0.14 * f;
    }
    for (unsigned a = 0; a < k; a++)
      theta[a] += dth[a];
  }
  for (unsigned a = 0; a < k; a++) {
    double cs = cos (theta[a]);
    if (fabs (cs) > 0.35)
      solver->phases.saved[top_var[a]] = (cs >= 0.0) ? 1 : -1;
  }
}

static void kissat_reset_best_assigned (kissat *solver) {
  if (!solver->best_assigned)
    return;
  kissat_extremely_verbose (solver,
                            "resetting best assigned trail height %u to 0",
                            solver->best_assigned);
  solver->best_assigned = 0;
}

static void kissat_reset_target_assigned (kissat *solver) {
  if (!solver->target_assigned)
    return;
  kissat_extremely_verbose (
      solver, "resetting target assigned trail height %u to 0",
      solver->target_assigned);
  solver->target_assigned = 0;
}

bool kissat_rephasing (kissat *solver) {
  if (!GET_OPTION (rephase))
    return false;
  if (!solver->stable)
    return false;
  return CONFLICTS > solver->limits.rephase.conflicts;
}

static char rephase_best (kissat *solver) {
  const value *const best = solver->phases.best;
  const value *const end_of_best = best + VARS;
  value const *b;

  value *const saved = solver->phases.saved;
  value *s, tmp;

  for (s = saved, b = best; b != end_of_best; s++, b++)
    if ((tmp = *b))
      *s = tmp;

  INC (rephased_best);

  return 'B';
}

static char rephase_original (kissat *solver) {
  const value initial_phase = INITIAL_PHASE;
  value *s = solver->phases.saved;
  const value *const end = s + VARS;
  while (s != end)
    *s++ = initial_phase;
  INC (rephased_original);
  return 'O';
}

static char rephase_inverted (kissat *solver) {
  const value inverted_initial_phase = -INITIAL_PHASE;
  value *s = solver->phases.saved;
  const value *const end = s + VARS;
  while (s != end)
    *s++ = inverted_initial_phase;
  INC (rephased_inverted);
  return 'I';
}

static char rephase_walking (kissat *solver) {
  assert (kissat_walking (solver));
  STOP (rephase);
  kissat_walk (solver);
  START (rephase);
  INC (rephased_walking);
  return 'W';
}

static char (*rephase_schedule[]) (kissat *) = {
    rephase_best, rephase_walking, rephase_inverted,
    rephase_best, rephase_walking, rephase_original,
};

#define size_rephase_schedule \
  (sizeof rephase_schedule / sizeof *rephase_schedule)

#ifndef QUIET

static const char *rephase_type_as_string (char type) {
  if (type == 'B')
    return "best";
  if (type == 'I')
    return "inverted";
  if (type == 'O')
    return "original";
  assert (type == 'W');
  return "walking";
}

#endif

static char reset_phases (kissat *solver) {
  const uint64_t count = GET (rephased);
  assert (count > 0);
  const uint64_t select = (count - 1) % (uint64_t) size_rephase_schedule;
  const char type =
      (solver->oracle_phases && (count == 1 || (count % 4 == 0)))
          ? rephase_oracle (solver)
          : rephase_schedule[select](solver);
  if (solver->kuramoto_rephase_enabled)
    rephase_kuramoto_active_core (solver);
  kissat_phase (
      solver, "rephase", GET (rephased), "%s phases in %s search mode",
      rephase_type_as_string (type), solver->stable ? "stable" : "focused");
  LOG ("copying saved phases as target phases");
  memcpy (solver->phases.target, solver->phases.saved, VARS);
  UPDATE_CONFLICT_LIMIT (rephase, rephased, NLOG3N, false);
  kissat_reset_target_assigned (solver);
  if (type == 'B')
    kissat_reset_best_assigned (solver);
  return type;
}

void kissat_rephase (kissat *solver) {
  kissat_backtrack_propagate_and_flush_trail (solver);
  assert (!solver->inconsistent);
  START (rephase);
  INC (rephased);
#ifndef QUIET
  const char type =
#endif
      reset_phases (solver);
  REPORT (0, type);
  STOP (rephase);
}
