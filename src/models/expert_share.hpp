#pragma once
// Expert sharing: a request's speculative rows routed onto a shared expert
// budget (Hibana-style budgeted selection, arXiv 2611.10469 §3.1.1 / App. A).
//
// A verify pass runs a request's rows through the same MoE layer at once,
// and each row's top-k names its own experts: eight rows can touch eighty
// experts where a row alone touches ten. The decode chain is bound by the
// experts' DRAM bytes, so the selection below trims a request's routes to a
// budget of `budget` distinct experts while keeping every row's strongest
// choices. It is LOSSY (the rows' outputs change whenever a route moves)
// and opt-in (engine.expert_share, default 0 = off).
//
// For each request (rows grouped by request id, padding rows — position < 0
// — excluded and left as the router wrote them), with n live rows:
//  1. the per-row guarantee g = max(min(2, keep), min(keep, 2 * budget / n));
//  2. each row ranks all experts by logit (descending, ties to the lower id)
//     and keeps the first min(kExpertShareCandidates, n_experts) as its
//     candidates; p is the
//     row's fp32 softmax over all experts (the router's op order);
//  3. score[e] = sum over the rows, in row order, of p[r][e] for the e in
//     row r's original top-k;
//  4. if the union of the rows' top-k fits the budget nothing changes;
//     otherwise S = the union of every row's top-g (the core) plus the
//     non-core experts with score > 0 by descending score (ties to the lower
//     id) until |S| = budget (a core already at or past the budget is S);
//  5. each row walks its candidates in rank order and keeps those in S, up
//     to top_k; a row whose kept set is its original top-k is left
//     untouched (bitwise the router's ids and weights);
//  6. a changed row's ids are its kept experts ascending, its weights their
//     probabilities normalized like the router's (the sum in ascending id
//     order, + 1e-20, a division per element, the scaling factor, bf16);
//     the unfilled slots ("holes") follow with id -1 and weight 0.
//
// A hole is a slot no expert runs in: launch_moe_slot_order gives it the
// padding key (order -1, so no slot kernel reads weights for it), and the
// slot accumulations skip zero-weight slots (bitwise the fma with weight 0
// over a finite value), so its unwritten down row never reaches a sum.
//
// expert_share_reference is the host oracle; launch_moe_share_routes
// (kernels/moe_launch.hpp) is the device step, bitwise this function when
// given the device's own probabilities.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/dtypes.hpp"

namespace dgpp {

constexpr int kExpertShareCandidates = 20;

// The per-row guarantee for n live rows of one request.
inline int expert_share_guarantee(int budget, int keep, int n) {
  if (n <= 0) return keep;
  return std::max(std::min(2, keep), std::min(keep, (2 * budget) / n));
}

// The router's fp32 softmax rows in the device's op order (the row max; each
// of 32 lanes sums exp(l - max) over its strided experts in ascending order;
// the xor tree; one division per expert). std::exp is not CUDA's expf, so
// the values can differ from the device's in the last bits: the bitwise
// comparisons feed the device's own probabilities instead.
inline void expert_share_softmax_rows(const float* logits, int rows, int n_experts, float* probs) {
  for (int r = 0; r < rows; ++r) {
    const float* l = logits + static_cast<size_t>(r) * n_experts;
    float* p = probs + static_cast<size_t>(r) * n_experts;
    float m = -INFINITY;
    for (int e = 0; e < n_experts; ++e) m = std::fmax(m, l[e]);
    float lane[32];
    for (int k = 0; k < 32; ++k) {
      float s = 0.f;
      for (int e = k; e < n_experts; e += 32) s = s + std::exp(l[e] - m);
      lane[k] = s;
    }
    for (int off = 16; off > 0; off >>= 1) {
      float next[32];
      for (int k = 0; k < 32; ++k) next[k] = lane[k] + lane[k ^ off];
      std::copy(next, next + 32, lane);
    }
    for (int e = 0; e < n_experts; ++e) p[e] = std::exp(l[e] - m) / lane[e % 32];
  }
}

// Rewrites ids / weights ([rows, top_k], the router's output) in place.
// logits / probs: [rows, n_experts]. positions (nullable: every row live),
// requests (nullable: one request). Returns the number of rows changed.
inline int expert_share_reference(const float* logits, const float* probs, int rows, int n_experts, int top_k,
                                  int budget, int keep, const int64_t* positions, const int32_t* requests,
                                  bool norm_topk, float routed_scaling_factor, int32_t* ids, float* weights) {
  const int C = std::min(kExpertShareCandidates, n_experts);
  if (top_k <= 0 || top_k > C || budget < top_k || budget > n_experts || keep < 1 || keep > top_k)
    throw std::invalid_argument("expert_share_reference: bad geometry or budget");
  const auto live = [&](int t) { return !positions || positions[t] >= 0; };
  const auto req = [&](int t) { return requests ? requests[t] : 0; };
  int changed = 0;
  std::vector<int> members;
  std::vector<int32_t> cand;
  std::vector<float> score;
  std::vector<uint8_t> flag;  // 1 union, 2 core, 4 selected
  for (int lead = 0; lead < rows; ++lead) {
    if (!live(lead)) continue;
    bool first = true;
    for (int t = 0; t < lead; ++t)
      if (live(t) && req(t) == req(lead)) first = false;
    if (!first) continue;
    members.clear();
    for (int t = lead; t < rows; ++t)
      if (live(t) && req(t) == req(lead)) members.push_back(t);
    const int n = static_cast<int>(members.size());
    if (n * top_k <= budget) continue;  // the union fits whatever it is
    const int g = expert_share_guarantee(budget, keep, n);
    // 2. candidates: the first C experts by logit, ties to the lower id.
    cand.assign(static_cast<size_t>(n) * C, -1);
    std::vector<int32_t> order(static_cast<size_t>(n_experts));
    for (int i = 0; i < n; ++i) {
      const float* l = logits + static_cast<size_t>(members[i]) * n_experts;
      for (int e = 0; e < n_experts; ++e) order[e] = e;
      std::partial_sort(order.begin(), order.begin() + C, order.end(), [&](int32_t a, int32_t b) {
        return l[a] > l[b] || (l[a] == l[b] && a < b);
      });
      std::copy(order.begin(), order.begin() + C, cand.begin() + static_cast<size_t>(i) * C);
    }
    // 3. scores over the rows' original top-k, in row order.
    score.assign(static_cast<size_t>(n_experts), 0.f);
    flag.assign(static_cast<size_t>(n_experts), 0);
    for (int i = 0; i < n; ++i) {
      const float* p = probs + static_cast<size_t>(members[i]) * n_experts;
      for (int j = 0; j < top_k; ++j) {
        const int e = cand[static_cast<size_t>(i) * C + j];
        score[e] = score[e] + p[e];
        flag[e] |= 1;
        if (j < g) flag[e] |= 2;
      }
    }
    int uni = 0, core = 0;
    for (int e = 0; e < n_experts; ++e) {
      uni += (flag[e] & 1) != 0;
      core += (flag[e] & 2) != 0;
    }
    if (uni <= budget) continue;
    // 4. S: the core, then the best non-core scores.
    std::vector<int32_t> extra;
    for (int e = 0; e < n_experts; ++e) {
      if (flag[e] & 2) flag[e] |= 4;
      else if ((flag[e] & 1) && score[e] > 0.f) extra.push_back(e);
    }
    std::sort(extra.begin(), extra.end(), [&](int32_t a, int32_t b) {
      return score[a] > score[b] || (score[a] == score[b] && a < b);
    });
    const int need = std::max(0, budget - core);
    for (int i = 0; i < need && i < static_cast<int>(extra.size()); ++i) flag[extra[i]] |= 4;
    // 5./6. the rows' kept experts.
    for (int i = 0; i < n; ++i) {
      const int t = members[i];
      int kept[kExpertShareCandidates];
      int k = 0;
      bool same = true;
      for (int c = 0; c < C && k < top_k; ++c) {
        const int e = cand[static_cast<size_t>(i) * C + c];
        if (flag[e] & 4) kept[k++] = e;
        else if (c < top_k) same = false;
      }
      if (same) continue;
      ++changed;
      std::sort(kept, kept + k);
      const float* p = probs + static_cast<size_t>(t) * n_experts;
      float denom = 0.f;
      for (int j = 0; j < k; ++j) denom = denom + p[kept[j]];
      denom = denom + 1e-20f;
      for (int j = 0; j < top_k; ++j) {
        const size_t at = static_cast<size_t>(t) * top_k + j;
        if (j < k) {
          const float w = norm_topk ? (p[kept[j]] / denom) * routed_scaling_factor : p[kept[j]] * routed_scaling_factor;
          ids[at] = kept[j];
          weights[at] = bf16_bits_to_float(float_to_bf16_bits(w));
        } else {
          ids[at] = -1;
          weights[at] = 0.f;
        }
      }
    }
  }
  return changed;
}

}  // namespace dgpp
