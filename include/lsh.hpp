 #pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <utility>   // για std::pair

// 1) Παράμετροι LSH
struct LSHParams {
    int seed;   // π.χ. 1
    int k;      // # προβολών ανά πίνακα
    int L;      // # πινάκων hash
    double w;   // πλάτος κάδου
};

// 2) Ευρετήριο LSH (μόνο interface εδώ)
class LSHIndex {
public:
    LSHIndex();  // δήλωση constructor (υλοποίηση στο .cpp)

    // Χτίσιμο index
    void build(const std::vector<std::vector<float>>& data, const LSHParams& p);

    // Προσεγγιστικό KNN: επιστρέφει (id, approx απόσταση)
    std::vector<std::pair<int,float>>
    queryKNN(const std::vector<float>& q, int N) const;

    // Προσεγγιστικό range: επιστρέφει ids με L2 <= R
    std::vector<int>
    rangeQuery(const std::vector<float>& q, float R) const;

private:
    using Key = std::string;  // π.χ. "12|-3|45|0"

    // --- context ---
    const std::vector<std::vector<float>>* data_ = nullptr; // δεν κατέχουμε τα data
    int dim_ = 0;
    LSHParams params_;

    // --- τυχαίες προβολές & μετατοπίσεις ---
    // A_[l][i][d] = συνιστώσα d της i-στής προβολής στον πίνακα l
    std::vector<std::vector<std::vector<float>>> A_; // [L][k][dim]
    // B_[l][i] = shift t στο [0, w)
    std::vector<std::vector<double>> B_;             // [L][k]

    // --- L hash tables: key -> λίστα από ids ---
    std::vector<std::unordered_map<Key, std::vector<int>>> tables_; // [L]

    // Φτιάχνει το g_l(x): ένωση k hash τιμών σε string
    Key make_key(int l, const std::vector<float>& x) const;
};
