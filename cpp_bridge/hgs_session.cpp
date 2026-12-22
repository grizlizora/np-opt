// MIT License — Persistent C++17 HGS-CVRP session ABI for bidirectional Rust<->HGS exchange (K1 <= 135L).

#include "AlgorithmParameters.h"
#include "Genetic.h"
#include "Individual.h"
#include "Params.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

namespace {
struct HgsSession {
    int n = 0, pop_added = 0, total_iters = 0;
    std::vector<double> xv, yv, dv, sv;
    std::vector<std::vector<double>> dist;
    std::vector<int> perm;
    std::unique_ptr<Params> params;
    std::unique_ptr<Genetic> solver;
    ~HgsSession() { solver.reset(); params.reset(); }
};
inline double elapsed_s(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

extern "C" void *hgs_session_create(int n, const double *x, const double *y, const double *demands, double capacity, int round_int, int seed, int min_vehicles, const uint32_t *csr_ptr, const uint32_t *csr_idx, const double *flat_dist_opt) {
    if (n < 2 || !x || !y || !demands || capacity <= 0.0) return nullptr;
    try {
        auto s = std::make_unique<HgsSession>();
        s->n = n; s->xv.assign(x, x + n); s->yv.assign(y, y + n); s->dv.assign(demands, demands + n); s->sv.assign(n, 0.0);
        s->perm.resize(n - 1); std::iota(s->perm.begin(), s->perm.end(), 1);
        const bool has_csr = (csr_ptr != nullptr && csr_idx != nullptr);
        if (!(has_csr && n - 1 >= 800)) {
            s->dist.assign(n, std::vector<double>(n, 0.0));
            for (int i = 0; i < n; ++i) {
                if (flat_dist_opt) { for (int j = 0; j < n; ++j) s->dist[i][j] = flat_dist_opt[i * n + j]; }
                else for (int j = i + 1; j < n; ++j) { double d = std::hypot(s->xv[i] - s->xv[j], s->yv[i] - s->yv[j]); if (round_int) d = std::round(d); s->dist[i][j] = d; s->dist[j][i] = d; }
            }
        }
        AlgorithmParameters ap = default_algorithm_parameters(); ap.timeLimit = 3600.0; ap.seed = seed;
        if (n >= 1500) { ap.mu = 10; ap.lambda = 16; ap.nbGranular = 20; } else if (n >= 800) { ap.mu = 14; ap.lambda = 24; ap.nbGranular = 24; }
        const double total_dem = std::accumulate(s->dv.begin() + 1, s->dv.end(), 0.0);
        const int nb_veh = std::max(static_cast<int>(std::ceil(1.3 * total_dem / capacity)) + 3, min_vehicles + 2);
        s->params = std::make_unique<Params>(s->xv, s->yv, s->dist, s->sv, s->dv, capacity, 1.e30, nb_veh, false, false, ap, has_csr, round_int != 0);
        if (has_csr) {
            for (int u = 1; u < n; ++u) {
                int added = 0;
                for (uint32_t idx = csr_ptr[u]; idx < csr_ptr[u + 1] && added < ap.nbGranular; ++idx) {
                    int v = static_cast<int>(csr_idx[idx]);
                    if (v >= 1 && v < n && v != u) { s->params->correlatedVertices[u].push_back(v); s->params->correlatedVertices[v].push_back(u); ++added; }
                }
            }
            for (int u = 1; u < n; ++u) { auto &nb = s->params->correlatedVertices[u]; std::sort(nb.begin(), nb.end()); nb.erase(std::unique(nb.begin(), nb.end()), nb.end()); }
        }
        s->solver = std::make_unique<Genetic>(*s->params); return s.release();
    } catch (...) { return nullptr; }
}
extern "C" int hgs_session_inject_routes(void *handle, const int *routes_flat, int routes_len, int run_ls, int add_raw) {
    if (!handle || !routes_flat || routes_len <= 0) return -1;
    try {
        auto *s = static_cast<HgsSession *>(handle);
        Individual ind(*s->params); ind.chromT.clear(); std::vector<uint8_t> seen(s->n, 0); int r = 0;
        for (int i = 0; i < routes_len; ++i) {
            int c = routes_flat[i];
            if (c == 0) { if (r < s->params->nbVehicles && !ind.chromR[r].empty()) ++r; }
            else { if (c < 1 || c >= s->n || seen[c] || r >= s->params->nbVehicles) return -2; seen[c] = 1; ind.chromR[r].push_back(c); ind.chromT.push_back(c); }
        }
        if (static_cast<int>(ind.chromT.size()) != s->n - 1) return -2;
        ind.evaluateCompleteCost(*s->params);
        bool added_raw = false;
        if (add_raw && ind.eval.isFeasible) { s->solver->population.addIndividual(ind, false); added_raw = true; if (!run_ls) ++s->pop_added; }
        if (run_ls) {
            Individual ls_ind = ind;
            s->solver->localSearch.run(ls_ind, s->params->penaltyCapacity, s->params->penaltyDuration);
            if (!added_raw || !ls_ind.eval.isFeasible || ls_ind.eval.penalizedCost + 1e-6 < ind.eval.penalizedCost || ls_ind.chromT != ind.chromT)
                s->solver->population.addIndividual(ls_ind, true);
            ++s->pop_added;
            if (!ls_ind.eval.isFeasible) {
                s->solver->localSearch.run(ls_ind, s->params->penaltyCapacity * 10.0, s->params->penaltyDuration * 10.0);
                if (ls_ind.eval.isFeasible) s->solver->population.addIndividual(ls_ind, false);
            }
        }
        return 0;
    } catch (...) { return -3; }
}

extern "C" int hgs_session_step(void *handle, double budget_s, int target_init, int *out_iters) {
    if (!handle) return -1;
    try {
        auto *s = static_cast<HgsSession *>(handle);
        const auto t0 = std::chrono::steady_clock::now();
        const double hard_dl = std::max(0.015, budget_s - 0.015), init_lim = (s->n <= 300 ? 0.30 : 0.15) * hard_dl;
        while (s->pop_added < std::max(2, target_init)) {
            if (s->pop_added >= 2 && elapsed_s(t0) >= init_lim) break;
            std::shuffle(s->perm.begin(), s->perm.end(), s->params->ran);
            Individual ind(*s->params); ind.chromT = s->perm; s->solver->split.generalSplit(ind, s->params->nbVehicles);
            if (elapsed_s(t0) < init_lim || s->pop_added < 2) s->solver->localSearch.run(ind, s->params->penaltyCapacity, s->params->penaltyDuration);
            s->solver->population.addIndividual(ind, true); ++s->pop_added;
        }
        int nbIter = 0, nbIterNonProd = 1;
        while (nbIter == 0 || elapsed_s(t0) < hard_dl) {
            s->solver->crossoverOX(s->solver->offspring, s->solver->population.getBinaryTournament(), s->solver->population.getBinaryTournament());
            s->solver->localSearch.run(s->solver->offspring, s->params->penaltyCapacity, s->params->penaltyDuration);
            bool isNewBest = s->solver->population.addIndividual(s->solver->offspring, true);
            if (!s->solver->offspring.eval.isFeasible && s->params->ran() % 2 == 0 && elapsed_s(t0) < hard_dl) {
                s->solver->localSearch.run(s->solver->offspring, s->params->penaltyCapacity * 10.0, s->params->penaltyDuration * 10.0);
                if (s->solver->offspring.eval.isFeasible) isNewBest = s->solver->population.addIndividual(s->solver->offspring, false) || isNewBest;
            }
            nbIterNonProd = isNewBest ? 1 : nbIterNonProd + 1; ++nbIter; ++s->total_iters;
            if (s->total_iters % s->params->ap.nbIterPenaltyManagement == 0) s->solver->population.managePenalties();
            if (nbIterNonProd >= s->params->ap.nbIter && elapsed_s(t0) < hard_dl) { s->solver->population.restart(); nbIterNonProd = 0; }
        }
        if (out_iters) *out_iters = nbIter;
        return 0;
    } catch (...) { return -3; }
}

extern "C" int hgs_session_get_best(void *handle, int *out_routes_flat, int *out_len, double *out_cost) {
    if (!handle || !out_routes_flat || !out_len || !out_cost) return -1;
    try {
        auto *s = static_cast<HgsSession *>(handle);
        const Individual *best = s->solver->population.getBestFeasible();
        if (!best) best = s->solver->population.getBestFound();
        if (!best) return -2;
        int pos = 0;
        for (const auto &r : best->chromR) { if (r.empty()) continue; for (int c : r) out_routes_flat[pos++] = c; out_routes_flat[pos++] = 0; }
        *out_len = pos; *out_cost = best->eval.isFeasible ? best->eval.distance : best->eval.penalizedCost; return 0;
    } catch (...) { return -3; }
}
extern "C" void hgs_session_destroy(void *handle) { delete static_cast<HgsSession *>(handle); }
