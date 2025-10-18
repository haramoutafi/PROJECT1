 #pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <utility>   // std::pair

// 1) Παράμετροι Hypercube
struct HypercubeParams {
    int seed   = 1;    // φύτρο RNG
    int kproj  = 14;   // # προβολών => μήκος bitstring
    double w   = 4.0;  // πλάτος κάδου στην προβολή
    int M      = 10;   // μέγιστοι υποψήφιοι που θα ελεγχθούν
    int probes = 2;    // πόσες κορυφές (bitstrings) θα επισκεφτούμε
};

// 2) Ευρετήριο Hypercube (interface)
class HypercubeIndex {
public:
    HypercubeIndex();  // θα υλοποιηθεί στο .cpp

    // Χτίσιμο index
    void build(const std::vector<std::vector<float>>& data, const HypercubeParams& p);

    // Προσεγγιστικό KNN: επιστρέφει (id, approx απόσταση)
    std::vector<std::pair<int,float>>
    queryKNN(const std::vector<float>& q, int N) const;

    // Προσεγγιστικό range: επιστρέφει ids με L2 <= R
    std::vector<int>
    rangeQuery(const std::vector<float>& q, float R) const;

private:
    using Code = std::string;  // bitstring μήκους kproj, π.χ. "010101..."

    // --- context ---
    const std::vector<std::vector<float>>* data_ = nullptr; // δεν κατέχουμε τα data
    int dim_ = 0;
    HypercubeParams params_;

    // --- τυχαίες προβολές & μετατοπίσεις ---
    // A_[i][d] = συνιστώσα d της i-στής προβολής (i=0..kproj-1)
    std::vector<std::vector<float>> A_; // [kproj][dim]
    // B_[i] = shift t στο [0, w)
    std::vector<double> B_;             // [kproj]

    // --- inverted structure: code -> λίστα από ids ---
    std::unordered_map<Code, std::vector<int>> table_;

    // Φτιάχνει τον κωδικό (bitstring) του x
    Code make_code(const std::vector<float>& x) const;

    // Επιστρέφει μέχρι 'probes' κορυφές σε αύξουσα Hamming απόσταση
    std::vector<Code> probe_vertices(const Code& c) const;
};
