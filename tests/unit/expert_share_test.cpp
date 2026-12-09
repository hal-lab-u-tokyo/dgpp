// Expert sharing's selection rule (models/expert_share.hpp), the host oracle
// on constructed logits: the cases of Hibana's selection oracle (union within
// the budget, a core past it, the per-row guarantee, ties) plus the engine's
// own contract (padding rows, requests independent of one another, holes).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/test.hpp"
#include "models/expert_share.hpp"

namespace {

void require(bool c, const std::string& w) {
  if (!c) throw std::runtime_error(w);
}

constexpr int K = 10;

struct Pass {
  int E = 0;
  std::vector<float> logits, probs;
  std::vector<int32_t> ids;
  std::vector<float> w;
  int rows() const { return static_cast<int>(logits.size()) / E; }
};

// A row whose `prefs` lead in that order (logit 10, 9.5, ...); every other
// expert trails at -5 - e / 1000 (the lower id first), or at exactly -5
// with `flat` (rows on disjoint experts then have equal softmax sums).
void add_row(Pass& p, const std::vector<int>& prefs, bool flat = false) {
  const size_t at = p.logits.size();
  p.logits.resize(at + static_cast<size_t>(p.E));
  for (int e = 0; e < p.E; ++e)
    p.logits[at + static_cast<size_t>(e)] = flat ? -5.f : -5.f - 0.001f * static_cast<float>(e);
  for (size_t i = 0; i < prefs.size(); ++i)
    p.logits[at + static_cast<size_t>(prefs[i])] = 10.f - 0.5f * static_cast<float>(i);
}

std::vector<int> range(int first, int n) {
  std::vector<int> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = first + i;
  return v;
}

// The router's routes: top-K by logit (ties to the lower id), ascending ids,
// the probabilities normalized (+1e-20) and rounded to bf16.
void route(Pass& p) {
  const int T = p.rows(), E = p.E;
  p.probs.assign(p.logits.size(), 0.f);
  dgpp::expert_share_softmax_rows(p.logits.data(), T, E, p.probs.data());
  p.ids.assign(static_cast<size_t>(T) * K, 0);
  p.w.assign(static_cast<size_t>(T) * K, 0.f);
  for (int t = 0; t < T; ++t) {
    const float* l = p.logits.data() + static_cast<size_t>(t) * E;
    std::vector<int> o(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) o[static_cast<size_t>(e)] = e;
    std::partial_sort(o.begin(), o.begin() + K, o.end(),
                      [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    std::sort(o.begin(), o.begin() + K);
    float d = 0.f;
    for (int j = 0; j < K; ++j) d += p.probs[static_cast<size_t>(t) * E + o[static_cast<size_t>(j)]];
    d += 1e-20f;
    for (int j = 0; j < K; ++j) {
      p.ids[static_cast<size_t>(t) * K + j] = o[static_cast<size_t>(j)];
      p.w[static_cast<size_t>(t) * K + j] = dgpp::bf16_bits_to_float(
          dgpp::float_to_bf16_bits(p.probs[static_cast<size_t>(t) * E + o[static_cast<size_t>(j)]] / d));
    }
  }
}

int share(Pass& p, int budget, int keep, const std::vector<int64_t>* pos = nullptr,
          const std::vector<int32_t>* req = nullptr) {
  return dgpp::expert_share_reference(p.logits.data(), p.probs.data(), p.rows(), p.E, K, budget, keep,
                                      pos ? pos->data() : nullptr, req ? req->data() : nullptr, true, 1.0f,
                                      p.ids.data(), p.w.data());
}

std::vector<int32_t> row_ids(const Pass& p, int t) {
  return {p.ids.begin() + static_cast<long>(t) * K, p.ids.begin() + static_cast<long>(t + 1) * K};
}
std::vector<float> row_w(const Pass& p, int t) {
  return {p.w.begin() + static_cast<long>(t) * K, p.w.begin() + static_cast<long>(t + 1) * K};
}

std::set<int> distinct_experts(const Pass& p, const std::vector<int>& rows) {
  std::set<int> s;
  for (int t : rows)
    for (int j = 0; j < K; ++j)
      if (p.ids[static_cast<size_t>(t) * K + j] >= 0) s.insert(p.ids[static_cast<size_t>(t) * K + j]);
  return s;
}

}  // namespace

DGPP_TEST(expert_share_guarantee_follows_rows_and_keep) {
  using dgpp::expert_share_guarantee;
  const int want16[][2] = {{1, 4}, {2, 4}, {4, 4}, {8, 4}, {9, 3}, {10, 3}, {11, 2}, {16, 2}, {32, 2}, {96, 2}};
  for (const auto& c : want16)
    require(expert_share_guarantee(16, 4, c[0]) == c[1],
            "g(16, 4, " + std::to_string(c[0]) + ") = " + std::to_string(expert_share_guarantee(16, 4, c[0])));
  require(expert_share_guarantee(16, 1, 1) == 1 && expert_share_guarantee(16, 1, 64) == 1, "keep 1 guarantees 1");
  require(expert_share_guarantee(16, 3, 16) == 2 && expert_share_guarantee(64, 10, 8) == 10, "keep caps g");
}

DGPP_TEST(expert_share_union_within_budget_is_unchanged) {
  Pass p;
  p.E = 64;
  add_row(p, range(0, 10));
  add_row(p, range(4, 10));  // union 0..13: 14 experts
  route(p);
  const auto ids = p.ids;
  const auto w = p.w;
  require(share(p, 16, 4) == 0, "no row should change");
  require(p.ids == ids && std::memcmp(p.w.data(), w.data(), w.size() * 4) == 0, "routes moved");
  // One row alone never changes, whatever the budget.
  Pass one;
  one.E = 64;
  add_row(one, range(30, 10));
  route(one);
  require(share(one, 10, 1) == 0, "a single row changed");
}

DGPP_TEST(expert_share_core_past_budget_is_the_set) {
  // Eight rows, disjoint twenty-expert candidate lists: g = 4, core = 32 > 16.
  Pass p;
  p.E = 256;
  for (int r = 0; r < 8; ++r) add_row(p, range(r * 20, 20));
  route(p);
  require(dgpp::expert_share_guarantee(16, 4, 8) == 4, "g");
  require(share(p, 16, 4) == 8, "every row changes");
  for (int r = 0; r < 8; ++r) {
    const auto ids = row_ids(p, r);
    const auto w = row_w(p, r);
    for (int j = 0; j < 4; ++j) require(ids[static_cast<size_t>(j)] == r * 20 + j, "row keeps its top-4");
    float sum = 0.f;
    for (int j = 0; j < 4; ++j) sum += w[static_cast<size_t>(j)];
    require(std::fabs(sum - 1.f) < 0.02f, "kept weights renormalized");
    for (int j = 4; j < K; ++j)
      require(ids[static_cast<size_t>(j)] == -1 && w[static_cast<size_t>(j)] == 0.f, "holes: id -1, weight 0");
  }
  std::vector<int> all = range(0, 8);
  require(distinct_experts(p, all).size() == 32, "the core is the set");
}

DGPP_TEST(expert_share_fills_budget_by_score_with_ties_to_lower_id) {
  // Two rows with the same logit pattern on disjoint experts: every score
  // ties pairwise, so the budget's last places go to the lower ids.
  Pass p;
  p.E = 64;
  add_row(p, range(40, 10), true);
  add_row(p, range(50, 10), true);
  route(p);
  // n = 2: g = 4, core {40..43, 50..53}; need 10 - 8 = 2: experts 44 and
  // 54 tie on score exactly (equal softmax rows up to a permutation), 44
  // wins, then 54. (The trailing candidates, ids 0..9, are outside the set.)
  require(share(p, 10, 4) == 2, "both rows change");
  require(row_ids(p, 0) == std::vector<int32_t>({40, 41, 42, 43, 44, -1, -1, -1, -1, -1}), "row 0");
  require(row_ids(p, 1) == std::vector<int32_t>({50, 51, 52, 53, 54, -1, -1, -1, -1, -1}), "row 1");
  // Budget 11: the next place is 45 (score tie with 55, lower id).
  Pass q;
  q.E = 64;
  add_row(q, range(40, 10), true);
  add_row(q, range(50, 10), true);
  route(q);
  share(q, 11, 4);
  require(row_ids(q, 0) == std::vector<int32_t>({40, 41, 42, 43, 44, 45, -1, -1, -1, -1}), "budget 11 row 0");
  require(row_ids(q, 1) == std::vector<int32_t>({50, 51, 52, 53, 54, -1, -1, -1, -1, -1}), "budget 11 row 1");
}

DGPP_TEST(expert_share_shared_experts_win_the_budget) {
  // Eight verify rows that agree on a common head and differ in their tails:
  // the common experts score highest and the tails are cut.
  Pass p;
  p.E = 128;
  for (int r = 0; r < 8; ++r) {
    std::vector<int> prefs = {0, 1, 2, 3, 4, 5};
    for (int j = 0; j < 4; ++j) prefs.push_back(40 + r * 4 + j);
    add_row(p, prefs);
  }
  route(p);
  const int changed = share(p, 16, 4);
  require(changed == 8, "tails cut");
  std::vector<int> all = range(0, 8);
  require(distinct_experts(p, all).size() <= 16, "the budget holds");
  for (int r = 0; r < 8; ++r) {
    const auto ids = row_ids(p, r);
    for (int e = 0; e < 6; ++e)
      require(std::find(ids.begin(), ids.end(), e) != ids.end(), "a shared head expert was dropped");
  }
}

DGPP_TEST(expert_share_negative_zero_ranks_as_zero) {
  // -0.0 and +0.0 compare equal: the result is the +0.0 pass's.
  Pass a, b;
  a.E = b.E = 64;
  for (int r = 0; r < 4; ++r) {
    std::vector<int> prefs = range(r * 12, 10);
    add_row(a, prefs);
    add_row(b, prefs);
  }
  a.logits[11] = -0.0f;
  b.logits[11] = 0.0f;
  a.logits[3] = 0.0f;
  b.logits[3] = 0.0f;
  route(a);
  route(b);
  share(a, 16, 4);
  share(b, 16, 4);
  require(a.ids == b.ids && std::memcmp(a.w.data(), b.w.data(), a.w.size() * 4) == 0, "-0.0 ranked differently");
}

DGPP_TEST(expert_share_padding_rows_are_untouched_and_excluded) {
  Pass p;
  p.E = 256;
  for (int r = 0; r < 6; ++r) add_row(p, range(r * 20, 20));
  route(p);
  Pass ref = p;
  // Rows 2 and 5 padding: the live four are the request.
  std::vector<int64_t> pos = {10, 11, -1, 12, 13, -1};
  const auto ids = p.ids;
  const auto w = p.w;
  share(p, 16, 4, &pos);
  for (int t : {2, 5})
    require(row_ids(p, t) == std::vector<int32_t>(ids.begin() + t * K, ids.begin() + (t + 1) * K) &&
                std::memcmp(p.w.data() + t * K, w.data() + t * K, K * 4) == 0,
            "a padding row moved");
  // The live rows alone, as their own pass.
  Pass live;
  live.E = 256;
  for (int r : {0, 1, 3, 4}) add_row(live, range(r * 20, 20));
  route(live);
  share(live, 16, 4);
  int i = 0;
  for (int t : {0, 1, 3, 4}) {
    require(row_ids(p, t) == row_ids(live, i), "padding changed a live row's route");
    require(row_w(p, t) == row_w(live, i), "padding changed a live row's weights");
    ++i;
  }
  // All padding: nothing happens.
  std::vector<int64_t> none(6, -1);
  require(share(ref, 16, 4, &none) == 0, "an all-padding pass changed");
}

DGPP_TEST(expert_share_requests_are_independent) {
  // Request 7's rows (budget-bound) interleaved with request 3's (whose
  // union fits): each request's result is its own pass's.
  Pass p;
  p.E = 256;
  std::vector<int32_t> req;
  for (int r = 0; r < 8; ++r) {
    add_row(p, range(r * 20, 20));
    req.push_back(7);
    add_row(p, range(200, 10));  // request 3: the same ten experts every row
    req.push_back(3);
  }
  route(p);
  const auto ids = p.ids;
  share(p, 16, 4, nullptr, &req);
  Pass a;
  a.E = 256;
  for (int r = 0; r < 8; ++r) add_row(a, range(r * 20, 20));
  route(a);
  share(a, 16, 4);
  for (int r = 0; r < 8; ++r) {
    require(row_ids(p, 2 * r) == row_ids(a, r) && row_w(p, 2 * r) == row_w(a, r), "request 7 coupled");
    require(row_ids(p, 2 * r + 1) == std::vector<int32_t>(ids.begin() + (2 * r + 1) * K, ids.begin() + (2 * r + 2) * K),
            "request 3 moved");
  }
  // One request across all sixteen rows does couple them.
  Pass one = p;
  route(one);
  share(one, 16, 4);
  std::vector<int> all = range(0, 16);
  require(distinct_experts(one, all).size() <= 26, "one request: the budget binds across every row");
}

DGPP_TEST(expert_share_rejects_out_of_range_settings) {
  Pass p;
  p.E = 64;
  add_row(p, range(0, 10));
  route(p);
  for (const auto& bk : std::vector<std::pair<int, int>>{{9, 4}, {65, 4}, {16, 0}, {16, 11}}) {
    bool threw = false;
    try {
      share(p, bk.first, bk.second);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "budget " + std::to_string(bk.first) + " keep " + std::to_string(bk.second) + " accepted");
  }
}
