// MIT License — Budget-disciplined zero-IO C++17 bridge into HGS-CVRP (K1 <= 135L).

#include "AlgorithmParameters.h"
#include "Genetic.h"
#include "Individual.h"
#include "Params.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

static inline double elapsed_s(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

extern "C" int solve_hgs_warm(
    int n, const double *x, const double *y, const double *demands,
    double capacity, int round_int, double time_limit_s, int seed,
    const uint32_t *csr_ptr, const uint32_t *csr_idx, const int *warm_giant,
    int *out_routes_flat, int *out_len, double *out_cost, int *out_iters)
{
    if (n < 2 || !x || !y || !demands || capacity <= 0.0 || !out_routes_flat || !out_len || !out_cost)
        return -1;

    const auto t0 = std::chrono::steady_clock::now();
    const double hard_dl = std::max(0.03, time_limit_s - 0.03);
    try {
        std::vector<double> xv(x, x + n), yv(y, y + n), dv(demands, demands + n), sv(n, 0.0);
        bool has_csr = (csr_ptr != nullptr && csr_idx != nullptr);
        std::vector<std::vector<double>> dist;
        if (!(has_csr && n - 1 >= 800)) {
            dist.assign(n, std::vector<double>(n, 0.0));
            for (int i = 0; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    double d = std::hypot(xv[i] - xv[j], yv[i] - yv[j]);
                    if (round_int) d = std::round(d);
                    dist[i][j] = d; dist[j][i] = d;
                }
            }
        }
        AlgorithmParameters ap = default_algorithm_parameters();
        ap.timeLimit = hard_dl;
        ap.seed = seed;
        if (n >= 1500) { ap.mu = 10; ap.lambda = 16; ap.nbGranular = 20; }
        else if (n >= 800) { ap.mu = 14; ap.lambda = 24; ap.nbGranular = 24; }

        Params params(xv, yv, dist, sv, dv, capacity, 1.e30, INT_MAX, false, false, ap, has_csr, round_int != 0);
        if (has_csr) {
            for (int u = 1; u < n; ++u) {
                int added = 0;
                for (uint32_t idx = csr_ptr[u]; idx < csr_ptr[u + 1] && added < ap.nbGranular; ++idx) {
                    int v = static_cast<int>(csr_idx[idx]);
                    if (v >= 1 && v < n && v != u) { params.correlatedVertices[u].push_back(v); params.correlatedVertices[v].push_back(u); ++added; }
                }
            }
            for (int u = 1; u < n; ++u) {
                auto &nb = params.correlatedVertices[u];
                std::sort(nb.begin(), nb.end()); nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
            }
        }

        Genetic solver(params);
        int pop_added = 0;
        // 1) Inject MERA warm-start seed(s), capped by wall-clock budget
        const double init_lim = (warm_giant && n >= 800) ? (0.20 * hard_dl) : (0.35 * hard_dl);
        if (warm_giant) {
            int max_warm = (elapsed_s(t0) > 0.5 * init_lim) ? 1 : 2;
            for (int copy = 0; copy < max_warm; ++copy) {
                if (copy > 0 && elapsed_s(t0) >= init_lim) break;
                Individual warm(params);
                for (int i = 0; i < n - 1; ++i) warm.chromT[i] = warm_giant[i];
                if (copy > 0 && n > 6) {
                    int a = (seed + copy * 17) % (n - 1), b = (seed + copy * 53 + 7) % (n - 1);
                    if (a > b) std::swap(a, b);
                    std::reverse(warm.chromT.begin() + a, warm.chromT.begin() + b + 1);
                }
                solver.split.generalSplit(warm, params.nbVehicles);
                solver.localSearch.run(warm, params.penaltyCapacity, params.penaltyDuration);
                solver.population.addIndividual(warm, true);
                ++pop_added;
            }
        }
        // 2) Time-bounded diverse initial population (trimmed when MERA warm-seed is present)
        int target_init = (warm_giant && n >= 800) ? 3 : (n >= 1500 ? 6 : (n >= 800 ? 10 : 18));
        std::vector<int> perm(n - 1); std::iota(perm.begin(), perm.end(), 1);
        while (pop_added < target_init) {
            if (pop_added >= 2 && elapsed_s(t0) >= init_lim) break;
            std::shuffle(perm.begin(), perm.end(), params.ran);
            Individual ind(params);
            ind.chromT = perm;
            solver.split.generalSplit(ind, params.nbVehicles);
            if (elapsed_s(t0) < init_lim || pop_added < 2)
                solver.localSearch.run(ind, params.penaltyCapacity, params.penaltyDuration);
            solver.population.addIndividual(ind, true);
            ++pop_added;
        }
        // 3) Budget-disciplined Genetic OX + LocalSearch loop (with stock restart)
        int nbIter = 0, nbIterNonProd = 1;
        while (nbIter == 0 || elapsed_s(t0) < hard_dl) {
            solver.crossoverOX(solver.offspring, solver.population.getBinaryTournament(), solver.population.getBinaryTournament());
            solver.localSearch.run(solver.offspring, params.penaltyCapacity, params.penaltyDuration);
            bool isNewBest = solver.population.addIndividual(solver.offspring, true);
            if (!solver.offspring.eval.isFeasible && params.ran() % 2 == 0 && elapsed_s(t0) < hard_dl) {
                solver.localSearch.run(solver.offspring, params.penaltyCapacity * 10.0, params.penaltyDuration * 10.0);
                if (solver.offspring.eval.isFeasible) isNewBest = solver.population.addIndividual(solver.offspring, false) || isNewBest;
            }
            nbIterNonProd = isNewBest ? 1 : nbIterNonProd + 1; ++nbIter;
            if (nbIter % params.ap.nbIterPenaltyManagement == 0) solver.population.managePenalties();
            if (nbIterNonProd >= params.ap.nbIter && elapsed_s(t0) < hard_dl) { solver.population.restart(); nbIterNonProd = 0; }
        }

        const Individual *best = solver.population.getBestFeasible();
        if (!best) best = solver.population.getBestFound();
        if (!best) return -2;
        int pos = 0;
        for (const auto &r : best->chromR) {
            if (r.empty()) continue;
            for (int c : r) out_routes_flat[pos++] = c;
            out_routes_flat[pos++] = 0;
        }
        *out_len = pos;
        *out_cost = best->eval.isFeasible ? best->eval.distance : best->eval.penalizedCost;
        if (out_iters) *out_iters = nbIter;
        return 0;
    } catch (...) {
        return -3;
    }
}
