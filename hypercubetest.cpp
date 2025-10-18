#include "hypercube.hpp"
#include <iostream>
int main() {
    std::vector<std::vector<float>> data = {
        {1,1}, {2,1}, {8,8}, {9,9}, {1.6f, 1.1f}
    };
    HypercubeParams p;
    p.seed=1; p.kproj=6; p.w=4.0; p.M=10; p.probes=3;

    HypercubeIndex hc;
    hc.build(data, p);

    std::vector<float> q{1.5f,1.0f};
    auto knn = hc.queryKNN(q, 2);
    std::cout << "KNN:\n";
    for (auto [id,dist] : knn) std::cout << id << " " << dist << "\n";

    auto ids = hc.rangeQuery(q, 1.0f);
    std::cout << "Range<=1:\n";
    for (int id : ids) std::cout << id << " ";
    std::cout << "\n";
}
