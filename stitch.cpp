// Min-marginals of the depth at each vertex of a chain with quadratic steps.
// The forward and backward sweeps take linear time in the number of labels.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define RB_PUBLIC extern "C" __declspec(dllexport)
#else
#define RB_PUBLIC extern "C"
#endif

namespace {
constexpr int max_labels = 256;

// min_i (f[i] + weight * (j-i)^2), via the lower envelope of parabolas.
// Each active parabola owns an interval beginning at start[k].
void step(const float* f, int n, float weight, float* out) {
    int index[max_labels] = {};
    float start[max_labels] = {};
    int last = 0;
    for (int j = 1; j < n; ++j) {
        float cut;
        for (;;) {
            int i = index[last];
            cut = 0.5f * (i + j + (f[j]-f[i]) / (weight*(j-i)));
            if (!last || cut > start[last]) break;
            --last;
        }
        start[++last] = cut;
        index[last] = j;
    }
    int k = 0;
    for (int j = 0; j < n; ++j) {
        while (k < last && start[k+1] <= j) ++k;
        int i = index[k];
        out[j] = f[i] + weight*(j-i)*(j-i);
    }
    float best = *std::min_element(out, out+n);
    for (int j = 0; j < n; ++j) out[j] -= best;
}
}

// `in` and `out` are disjoint contiguous H x W x N arrays of float32.
RB_PUBLIC int marginal(const float* in, float* out, int h, int w, int n,
                       int axis, float weight, float cap) try {
    if (!in || !out || h < 1 || w < 1 || h > 1000000 || w > 1000000 ||
        n < 2 || n > max_labels || int64_t(h)*w*n > 1000000000 ||
        (axis != 0 && axis != 1) || !(weight > 0) || !(cap > 0)) return 0;
    int len = axis ? w : h, stride = axis ? n : w*n, count = axis ? h : w;
    std::vector<float> tmp(len*n);
    std::array<float,max_labels> left, right;
    for (int s = 0; s < count; ++s) {
        int start = axis ? s*w*n : s*n;
        left.fill(0.f);
        right.fill(0.f);
        for (int j = 0; j < len; ++j) {
            auto x = in + start + j*stride;
            auto z = tmp.data() + j*n;
            for (int l = 0; l < n; ++l) z[l] = x[l] + left[l];
            step(z,n,weight,left.data());
        }
        for (int j = len-1; j >= 0; --j) {
            int a = start + j*stride;
            auto z = out + a;
            for (int l = 0; l < n; ++l) {
                z[l] = tmp[j*n+l] + right[l];
                left[l] = in[a+l] + right[l];
            }
            float best = *std::min_element(z,z+n);
            for (int l = 0; l < n; ++l) z[l] = std::min(cap,z[l]-best);
            step(left.data(),n,weight,right.data());
        }
    }
    return 1;
} catch (...) {
    return 0;
}
