#include "gemm_common.h"
int main() {
    std::vector<float> a(1000), b(1000);
    fill_random(a, 1);
    fill_random(b, 1);
    std::cout << "same:    " << max_rel_error(a, b) << "\n";  // 0
    b[500] += 0.5f;
    std::cout << "changed: " << max_rel_error(b, a) << "\n";  // about 0.5
    b[500] = NAN;
    std::cout << "nan:     " << max_rel_error(b, a) << "\n";  // inf
}