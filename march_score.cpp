// RectoBridge. Same normal-line test as ray_check.py for 8-voxel depth maps.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define RB_API extern "C" __declspec(dllexport)
#else
#define RB_API extern "C"
#endif

namespace {
constexpr double eps = 1e-7;

// Each cell splits along its NW-SE diagonal. Depth is affine on each half.
double distance(const float* g, int size, const double* p, const double* u) {
    double best = std::numeric_limits<double>::infinity();
    if (!(p[0] >= -6 && p[0] <= 8 * (size - 1) + 6 && p[1] >= -6 && p[1] <= 8 * (size - 1) + 6))
        return best;
    int top = std::max(0, int((p[0] - 6) / 8 - eps));
    int bottom = std::min(size - 2, int((p[0] + 6) / 8 + eps));
    int left = std::max(0, int((p[1] - 6) / 8 - eps));
    int right = std::min(size - 2, int((p[1] + 6) / 8 + eps));
    for (int i = top; i <= bottom; ++i) {
        for (int j = left; j <= right; ++j) {
            auto v = g + i * size + j;
            double a = v[0], b = v[size], c = v[size + 1], d = v[1];
            if (!a || !b || !c || !d) continue;
            if (p[2] < std::min({a, b, c, d}) - 6 || p[2] > std::max({a, b, c, d}) + 6) continue;
            if (std::max({std::abs(a - b), std::abs(b - c), std::abs(c - d), std::abs(d - a)}) >
                std::sqrt(45 * 45 - 64.0))
                continue;
            for (int half : {0, 1}) {
                double y = (half ? c - d : b - a) / 8;
                double x = (half ? d - a : c - b) / 8;
                double denom = u[2] - u[0] * y - u[1] * x;
                if (std::abs(denom) < 0.85 * std::sqrt(1 + y * y + x * x)) continue;
                double dy = p[0] - 8 * i, dx = p[1] - 8 * j;
                double t = (a + y * dy + x * dx - p[2]) / denom;
                if (std::abs(t) > 6) continue;
                dy = (dy + t * u[0]) / 8;
                dx = (dx + t * u[1]) / 8;
                double large = half ? dx : dy, small = half ? dy : dx;
                if (large <= 1 + eps && small >= -eps && large - small >= -eps)
                    best = std::min(best, std::abs(t));
            }
        }
    }
    return best;
}
} // namespace

// All charts in a batch share the same top-left corner. Positions are in
// native voxels relative to that corner, ordered as row, column, depth.
RB_API int intersections(const float* g, int side, int count, const double* p, const double* u,
                         int n, double* out) {
    if (!g || !p || !u || !out || side < 2 || side > 101 || count < 1 || count > 1024 || n < 1 ||
        n > 1000000 || int64_t(n) * count > 100000000)
        return 0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < n; ++j)
            out[i * n + j] = distance(g + i * side * side, side, p + 3 * j, u + 3 * j);
    }
    return 1;
}
