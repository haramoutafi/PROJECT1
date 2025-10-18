#include "lsh.hpp"
#include <random>
#include <cmath>
#include <sstream>
#include <unordered_set>
#include <algorithm>

// μικρό helper
static inline double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        s += (double)a[i] * (double)b[i];
    return s;
}

LSHIndex::LSHIndex() = default;

void LSHIndex::build(const std::vector<std::vector<float>>& data, const LSHParams& p) {
    data_   = &data;
    dim_    = data.empty() ? 0 : (int)data[0].size();
    params_ = p;

    A_.assign(p.L, std::vector<std::vector<float>>(p.k, std::vector<float>(dim_)));
    B_.assign(p.L, std::vector<double>(p.k));
    tables_.assign(p.L, {});

    std::mt19937 rng((unsigned)p.seed);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_real_distribution<double> U(0.0, p.w);

    for (int l = 0; l < p.L; ++l) {
        for (int i = 0; i < p.k; ++i) {
            for (int d = 0; d < dim_; ++d)
                A_[l][i][d] = (float)N01(rng);
            B_[l][i] = U(rng);
        }
    }

    for (int id = 0; id < (int)data.size(); ++id) {
        for (int l = 0; l < p.L; ++l) {
            Key key = make_key(l, data[id]);
            tables_[l][key].push_back(id);
        }
    }
}

LSHIndex::Key LSHIndex::make_key(int l, const std::vector<float>& x) const {
    std::ostringstream oss;
    for (int i = 0; i < params_.k; ++i) {
        double proj = dot(A_[l][i], x) + B_[l][i];
        long long h = (long long)std::floor(proj / params_.w);
        if (i) oss << '|';
        oss << h;
    }
    return oss.str();
}

std::vector<std::pair<int,float>>
LSHIndex::queryKNN(const std::vector<float>& q, int N) const {
    std::unordered_set<int> cand;
    for (int l = 0; l < params_.L; ++l) {
        Key key = make_key(l, q);
        auto it = tables_[l].find(key);
        if (it != tables_[l].end()) cand.insert(it->second.begin(), it->second.end());
    }
    if (cand.empty() && data_ && !data_->empty())
        for (int i = 0; i < std::min(256, (int)data_->size()); ++i)
            cand.insert(i);

    std::vector<std::pair<int,float>> res;
    res.reserve(cand.size());
    for (int id : cand) {
        const auto& x = (*data_)[id];
        double dist2 = 0.0;
        for (int d = 0; d < dim_; ++d) {
            double diff = (double)x[d] - (double)q[d];
            dist2 += diff * diff;
        }
        res.emplace_back(id, (float)std::sqrt(dist2));
    }

    if (N > (int)res.size()) N = (int)res.size();
    if (N > 0 && !res.empty()) {
        std::nth_element(res.begin(), res.begin() + N, res.end(),
                         [](auto& a, auto& b){ return a.second < b.second; });
        res.resize(N);
        std::sort(res.begin(), res.end(),
                  [](auto& a, auto& b){ return a.second < b.second; });
    }
    return res;
}

std::vector<int>
LSHIndex::rangeQuery(const std::vector<float>& q, float R) const {
    std::unordered_set<int> cand;
    for (int l = 0; l < params_.L; ++l) {
        Key key = make_key(l, q);
        auto it = tables_[l].find(key);
        if (it != tables_[l].end()) cand.insert(it->second.begin(), it->second.end());
    }

    std::vector<int> ids;
    ids.reserve(cand.size());
    const double R2 = (double)R * (double)R;
    for (int id : cand) {
        const auto& x = (*data_)[id];
        double dist2 = 0.0;
        for (int d = 0; d < dim_; ++d) {
            double diff = (double)x[d] - (double)q[d];
            dist2 += diff * diff;
        }
        if (dist2 <= R2) ids.push_back(id);
    }
    return ids;
}
