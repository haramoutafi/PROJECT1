#include "./hypercube.hpp"
#include <random>
#include <cmath>
#include <sstream>
#include <unordered_set>
#include <algorithm>

 HypercubeIndex ::HypercubeIndex()=default;// constructor


 // μικρό helper για dot
static inline double dot(const std::vector<float>& a, const std::vector<float>& b){
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (double)a[i] * (double)b[i];
    return s;
}

  void HypercubeIndex :: build(const std::vector<std::vector<float>>& data, const HypercubeParams& p){
    data_   = &data;                       // this->data
    dim_    = data.empty() ? 0 : (int)data[0].size();
    params_ = p;
// allocate for a kai b
   A_.assign(p.kproj, std::vector<float>(dim_));
   B_.assign(p.kproj,(0.0));

    std::mt19937 rng((unsigned)p.seed);//φτιάχνει γεννήτρια τυχαίων αριθμών (Mersenne Twister).
    std::normal_distribution<double> N01(0.0, 1.0);//παράγεις τα στοιχεία των τυχαίων διανυσμάτων προβολής A με Γκσουσιανή Κατανομή
    std::uniform_real_distribution<double> U(0.0, p.w);//για τα shifts B
    
    
    //ΓΈΜΙΣΜΑ Α,Β
    for(int i=0;i<p.kproj;i++){
        for (int d=0; d<dim_; d++){
            A_[i][d]=(float)N01(rng);


        }
            B_[i]=U(rng);
    }

    //kαθάρισμα +  γέμισμα table_
    table_.clear();
    for (int id = 0; id < (int)data.size(); ++id) {
        Code code = make_code(data[id]);  // θα υλοποιηθεί αμέσως πιο κάτω
        table_[code].push_back(id);
    }

};
//μετατρέπει x → bitstring
HypercubeIndex::Code
HypercubeIndex::make_code(const std::vector<float>& x) const {
    Code bits; bits.reserve(params_.kproj);
    for (int i = 0; i < params_.kproj; ++i) {
        double proj = dot(A_[i], x) + B_[i];
        long long h = (long long)std::floor(proj / params_.w);
        bits.push_back( (char)('0' + (h & 1LL)) ); // 0 ή 1
    }
    return bits;
}
std::vector<HypercubeIndex::Code>
HypercubeIndex::probe_vertices(const Code& c) const {
    std::vector<Code> out;
    if (params_.probes <= 0) return out;
    out.reserve((size_t)params_.probes);

    const int k = params_.kproj;

    // Hamming 0: η ίδια κορυφή
    out.push_back(c);
    if ((int)out.size() >= params_.probes) return out;

    // Hamming 1: flip κάθε bit χωριστά
    for (int i = 0; i < k && (int)out.size() < params_.probes; ++i) {
        Code t = c;
        t[i] = (t[i] == '0') ? '1' : '0';
        out.push_back(std::move(t));
    }
    if ((int)out.size() >= params_.probes) return out;

    // Hamming 2: flip ζεύγη bits
    for (int i = 0; i < k && (int)out.size() < params_.probes; ++i) {
        for (int j = i + 1; j < k && (int)out.size() < params_.probes; ++j) {
            Code t = c;
            t[i] = (t[i] == '0') ? '1' : '0';
            t[j] = (t[j] == '0') ? '1' : '0';
            out.push_back(std::move(t));
        }
    }

    
    return out;
}
std::vector<std::pair<int,float>>
HypercubeIndex::queryKNN(const std::vector<float>& q, int N) const {
    if (!data_ || data_->empty() || N <= 0) return {};

    // 1) Κωδικός query
    Code qc = make_code(q);

    // 2) Κορυφές προς probing (Hamming 0,1,2... μέχρι probes)
    auto verts = probe_vertices(qc);

    // 3) Υποψήφιοι μέχρι M
    std::unordered_set<int> cand;
    for (const auto& v : verts) {
        auto it = table_.find(v);
        if (it == table_.end()) continue;
        for (int id : it->second) {
            cand.insert(id);
            if ((int)cand.size() >= params_.M) break;
        }
        if ((int)cand.size() >= params_.M) break;
    }

    // Fallback αν δεν βρεθεί τίποτα
    if (cand.empty()) {
        int take = std::min(params_.M, (int)data_->size());
        for (int i = 0; i < take; ++i) cand.insert(i);
    }

    // 4) Υπολόγισε αποστάσεις και κράτα top-N
    std::vector<std::pair<int,float>> res;
    res.reserve(cand.size());
    for (int id : cand) {
        const auto& x = (*data_)[id];
        double s = 0.0;
        for (int d = 0; d < dim_; ++d) {
            double df = (double)x[d] - (double)q[d];
            s += df * df;
        }
        res.emplace_back(id, (float)std::sqrt(s));
    }

    if (N > (int)res.size()) N = (int)res.size();
    if (N > 0 && !res.empty()) {
        std::nth_element(res.begin(), res.begin() + N, res.end(),
                         [](const auto& a, const auto& b){ return a.second < b.second; });
        res.resize(N);
        std::sort(res.begin(), res.end(),
                  [](const auto& a, const auto& b){ return a.second < b.second; });
    }
    return res;
}
std::vector<int>
HypercubeIndex::rangeQuery(const std::vector<float>& q, float R) const {
    if (!data_ || data_->empty() || R < 0.0f) return {};

    Code qc = make_code(q);
    auto verts = probe_vertices(qc);

    std::unordered_set<int> cand;
    for (const auto& v : verts) {
        auto it = table_.find(v);
        if (it == table_.end()) continue;
        for (int id : it->second) {
            cand.insert(id);
            if ((int)cand.size() >= params_.M) break;
        }
        if ((int)cand.size() >= params_.M) break;
    }

    std::vector<int> ids;
    ids.reserve(cand.size());
    const double R2 = (double)R * (double)R;

    for (int id : cand) {
        const auto& x = (*data_)[id];
        double s = 0.0;
        for (int d = 0; d < dim_; ++d) {
            double df = (double)x[d] - (double)q[d];
            s += df * df;
        }
        if (s <= R2) ids.push_back(id);
    }
    return ids;
}







