#include "reduce.h"
#include "allocate.h"
#include "collect.h"
#include "inline.h"
#include "print.h"
#include "rank.h"
#include "report.h"
#include "tiers.h"
#include "trail.h"

#include <inttypes.h>
#include <math.h>
#include <string.h>

bool kissat_reducing (kissat *solver) {
  if (!GET_OPTION (reduce))
    return false;
  if (!solver->statistics.clauses_redundant)
    return false;
  if (CONFLICTS < solver->limits.reduce.conflicts)
    return false;
  return true;
}

typedef struct reducible reducible;

struct reducible {
  uint64_t rank;
  unsigned ref;
};

#define RANK_REDUCIBLE(RED) (RED).rank

// clang-format off
typedef STACK (reducible) reducibles;
// clang-format on

static bool collect_reducibles (kissat *solver, reducibles *reds,
                                reference start_ref) {
  assert (start_ref != INVALID_REF);
  assert (start_ref <= SIZE_STACK (solver->arena));
  ward *const arena = BEGIN_STACK (solver->arena);
  clause *start = (clause *) (arena + start_ref);
  const clause *const end = (clause *) END_STACK (solver->arena);
  assert (start < end);
  while (start != end && !start->redundant)
    start = kissat_next_clause (start);
  if (start == end) {
    solver->first_reducible = INVALID_REF;
    LOG ("no reducible clause candidate left");
    return false;
  }
  const reference redundant = (ward *) start - arena;
#ifdef LOGGING
  if (redundant < solver->first_reducible)
    LOG ("updating start of redundant clauses from %zu to %zu",
         (size_t) solver->first_reducible, (size_t) redundant);
  else
    LOG ("no update to start of redundant clauses %zu",
         (size_t) solver->first_reducible);
#endif
  solver->first_reducible = redundant;
  const unsigned tier1 = TIER1;
  const unsigned tier2 = MAX (tier1, TIER2);
  assert (tier1 <= tier2);
  for (clause *c = start; c != end; c = kissat_next_clause (c)) {
    if (!c->redundant)
      continue;
    if (c->garbage)
      continue;
    const unsigned used = c->used;
    if (used)
      c->used = used - 1;
    if (c->reason)
      continue;
    const unsigned glue = c->glue;
    if (glue <= tier1 && used)
      continue;
    if (glue <= tier2 && used >= MAX_USED - 1)
      continue;
    assert (kissat_clause_in_arena (solver, c));
    reducible red;
    const uint64_t negative_size = ~c->size;
    const uint64_t negative_glue = ~c->glue;
    red.rank = negative_size | (negative_glue << 32);
    red.ref = (ward *) c - arena;
    PUSH_STACK (*reds, red);
  }
  if (EMPTY_STACK (*reds)) {
    kissat_phase (solver, "reduce", GET (reductions),
                  "did not find any reducible redundant clause");
    return false;
  }
  return true;
}

#define USEFULNESS RANK_REDUCIBLE

static void sort_reducibles (kissat *solver, reducibles *reds) {
  RADIX_STACK (reducible, uint64_t, *reds, USEFULNESS);
}

void kissat_config_knee (kissat *solver, bool enable, double base,
                         double step, double max_lambda) {
  solver->knee_governor_enabled = enable;
  solver->knee_lambda_base = base;
  solver->knee_lambda_step = step;
  solver->knee_lambda_max = max_lambda;
  solver->knee_ema = 6.0;
  solver->knee_updates = 0;
}

static double apply_qarzite_lbd_knee (kissat *solver, reducibles *reds,
                                      double default_fraction) {
  if (!solver->knee_governor_enabled)
    return default_fraction;
  uint64_t count_bin[33];
  memset (count_bin, 0, sizeof count_bin);
  ward *arena = BEGIN_STACK (solver->arena);
  for (const reducible *p = BEGIN_STACK (*reds), *end = END_STACK (*reds);
       p != end; p++) {
    const clause *c = (const clause *) (arena + p->ref);
    unsigned g = c->glue;
    if (g < 1)
      g = 1;
    else if (g > 32)
      g = 32;
    count_bin[g]++;
  }
  const uint64_t *used_glue = solver->statistics.used[solver->stable].glue;
  double total_u = 0.0, total_w = 0.0;
  for (unsigned l = 1; l <= 16; l++) {
    if (l <= MAX_GLUE_USED)
      total_u += (double) used_glue[l];
    total_w += (double) count_bin[l];
  }
  if (total_u < 1.0 || total_w < 1.0)
    return default_fraction;
  const uint64_t rcnt = GET (reductions);
  if (rcnt <= 2)
    return default_fraction;
  double cum_u = 0.0, cum_w = 0.0, best_score = -1e9;
  unsigned best_l = 6;
  double lambda = solver->knee_lambda_base +
                  solver->knee_lambda_step * (double) rcnt;
  if (lambda > solver->knee_lambda_max)
    lambda = solver->knee_lambda_max;
  for (unsigned l = 1; l <= 16; l++) {
    if (l <= MAX_GLUE_USED)
      cum_u += (double) used_glue[l];
    cum_w += (double) count_bin[l];
    if (l >= 2) {
      double score = (cum_u / total_u) - lambda * (cum_w / total_w);
      if (score > best_score) {
        best_score = score;
        best_l = l;
      }
    }
  }
  solver->knee_ema =
      (solver->knee_updates++ == 0)
          ? (double) best_l
          : (0.30 * (double) best_l + 0.70 * solver->knee_ema);
  unsigned t1 = (unsigned) (solver->knee_ema * 0.45 + 0.5);
  if (t1 < 2)
    t1 = 2;
  else if (t1 > 4)
    t1 = 4;
  unsigned t2 = (unsigned) (solver->knee_ema + 0.5);
  if (t2 < 4)
    t2 = 4;
  else if (t2 > 10)
    t2 = 10;
  if (t2 < t1)
    t2 = t1;
  solver->tier1[0] = t1;
  solver->tier1[1] = t1;
  solver->tier2[0] = t2;
  solver->tier2[1] = t2;
  double keep = 0.25 + 0.50 * ((solver->knee_ema - 2.0) / 14.0);
  if (keep < 0.25)
    keep = 0.25;
  else if (keep > 0.75)
    keep = 0.75;
  double blend = ((double) (rcnt - 2)) / 3.0;
  if (blend > 1.0)
    blend = 1.0;
  return (1.0 - blend) * default_fraction + blend * (1.0 - keep);
}

static void mark_less_useful_clauses_as_garbage (kissat *solver,
                                                 reducibles *reds) {
  statistics *statistics = &solver->statistics;
  const double high = GET_OPTION (reducehigh) * 0.1;
  const double low = GET_OPTION (reducelow) * 0.1;
  double percent;
  if (low < high) {
    const double delta = high - low;
    percent = high - delta / log10 (statistics->reductions + 9);
  } else
    percent = low;
  double fraction = apply_qarzite_lbd_knee (solver, reds, percent / 100.0);
  const size_t size = SIZE_STACK (*reds);
  size_t target = size * fraction;
#ifndef QUIET
  const size_t clauses =
      statistics->clauses_irredundant + statistics->clauses_redundant;
  kissat_phase (solver, "reduce", GET (reductions),
                "reducing %zu (%.0f%%) out of %zu (%.0f%%) "
                "reducible clauses",
                target, kissat_percent (target, size), size,
                kissat_percent (size, clauses));
#endif
  unsigned reduced = 0, reduced1 = 0, reduced2 = 0, reduced3 = 0;
  ward *arena = BEGIN_STACK (solver->arena);
  const reducible *const begin = BEGIN_STACK (*reds);
  const reducible *const end = END_STACK (*reds);
  const unsigned tier1 = TIER1;
  const unsigned tier2 = TIER2;
  for (const reducible *p = begin; p != end && target--; p++) {
    clause *c = (clause *) (arena + p->ref);
    assert (kissat_clause_in_arena (solver, c));
    assert (!c->garbage);
    assert (!c->reason);
    assert (c->redundant);
    LOGCLS (c, "reducing");
    kissat_mark_clause_as_garbage (solver, c);
    reduced++;
    if (c->glue <= tier1)
      reduced1++;
    else if (c->glue <= tier2)
      reduced2++;
    else
      reduced3++;
  }
  ADD (clauses_reduced_tier1, reduced1);
  ADD (clauses_reduced_tier2, reduced2);
  ADD (clauses_reduced_tier3, reduced3);
  ADD (clauses_reduced, reduced);
}

int kissat_reduce (kissat *solver) {
  START (reduce);
  INC (reductions);
  kissat_phase (solver, "reduce", GET (reductions),
                "reduce limit %" PRIu64 " hit after %" PRIu64 " conflicts",
                solver->limits.reduce.conflicts, CONFLICTS);
  kissat_compute_and_set_tier_limits (solver);
  bool compact = kissat_compacting (solver);
  reference start = compact ? 0 : solver->first_reducible;
  if (start != INVALID_REF) {
#ifndef QUIET
    size_t arena_size = SIZE_STACK (solver->arena);
    size_t words_to_sweep = arena_size - start;
    size_t bytes_to_sweep = sizeof (word) * words_to_sweep;
    kissat_phase (solver, "reduce", GET (reductions),
                  "reducing clauses after offset %" REFERENCE_FORMAT
                  " in arena",
                  start);
    kissat_phase (solver, "reduce", GET (reductions),
                  "reducing %zu words %s %.0f%%", words_to_sweep,
                  FORMAT_BYTES (bytes_to_sweep),
                  kissat_percent (words_to_sweep, arena_size));
#endif
    if (kissat_flush_and_mark_reason_clauses (solver, start)) {
      reducibles reds;
      INIT_STACK (reds);
      if (collect_reducibles (solver, &reds, start)) {
        sort_reducibles (solver, &reds);
        mark_less_useful_clauses_as_garbage (solver, &reds);
        RELEASE_STACK (reds);
        kissat_sparse_collect (solver, compact, start);
      } else if (compact)
        kissat_sparse_collect (solver, compact, start);
      else
        kissat_unmark_reason_clauses (solver, start);
    } else
      assert (solver->inconsistent);
  } else
    kissat_phase (solver, "reduce", GET (reductions), "nothing to reduce");
  kissat_classify (solver);
  UPDATE_CONFLICT_LIMIT (reduce, reductions, SQRT, false);
  solver->last.conflicts.reduce = CONFLICTS;
  REPORT (0, '-');
  STOP (reduce);
  return solver->inconsistent ? 20 : 0;
}
