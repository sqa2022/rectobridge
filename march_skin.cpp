// Locate an inward face at a broad foreground run. Coordinates are local to M7.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define SKIN_API extern "C" __declspec(dllexport)
#else
#define SKIN_API extern "C"
#endif

namespace {
struct Pair {
    float sum = 0;
    float mass = 0;
};

void blur(const std::vector<Pair>& src, std::vector<Pair>& dest, int side, int stride) {
    // Gaussian, sigma one chart cell. Truncate at four, with zero outside the patch.
    static constexpr float k[] = {1.f, .60653066f, .13533528f, .011109f, .00033546f};
    for (int q = 0; q < side * side; ++q) {
        int col = (q / stride) % side;
        Pair p;
        for (int j = std::max(-4, -col); j <= std::min(4, side - 1 - col); j++) {
            const auto& a = src[q + j * stride];
            p.sum += a.sum * k[std::abs(j)];
            p.mass += a.mass * k[std::abs(j)];
        }
        dest[q] = p;
    }
}
} // namespace

SKIN_API int inner_skin(const uint8_t* v, int h, int w, int depth, int row, int col,
                        float center, int side, int n, float* charts, uint8_t* moved) try {
    if (!v || !charts || !moved || h < 8 || w < 8 || depth < 8 || h > 4096 || w > 4096 ||
        depth > 4096 || n < 1 || n > 1024 || side < 5 || side > 101 || side % 2 == 0 ||
        row < 0 || col < 0 || row >= h || col >= w || !std::isfinite(center)) return 0;
    const int r = side / 2;
    std::vector<Pair> a(side * side), b(side * side);
    for (int j = 0; j < n; ++j) {
        float* g = charts + j * side * side;
        moved[j] = 0;
        auto line = [&](int y, int x) {
            int i = row + 2 * (y - r), t = col + 2 * (x - r);
            if (i < 0 || i >= h || t < 0 || t >= w) return static_cast<const uint8_t*>(nullptr);
            return v + (size_t(i) * w + t) * depth;
        };
        int hits = 0;
        for (int y = r - 2; y <= r + 2; ++y) {
            for (int x = r - 2; x <= r + 2; ++x) {
                float d = g[y * side + x];
                auto ray = line(y, x);
                if (!ray || !(d > 0 && d < 4 * depth)) continue;
                int k = int(std::nearbyint(d / 4));
                for (int t = std::max(0, k - 2); t <= std::min(depth - 1, k + 2); t++)
                    hits += ray[t] > 0;
            }
        }
        if (hits < 38) continue;
        const float sign = center > g[r * (side + 1)] ? 1.f : -1.f;
        for (int q = 0; q < side * side; ++q) {
            a[q] = {};
            if (!g[q]) continue;
            auto ray = line(q / side, q % side);
            if (!ray || !(g[q] > 0 && g[q] < 4 * depth)) return 0;
            float location = g[q] / 4;
            int k = int(std::nearbyint(location));
            float edge = -9;
            for (int t = std::max(0, k - 2); t <= std::min(depth - 1, k + 2); t++) {
                float step = sign * (t - location);
                if (ray[t] && step <= 1.5f) edge = std::max(edge, step);
            }
            a[q] = {edge >= -.75f ? 4 * sign * (edge + 1) : 0.f, 1.f};
        }
        blur(a, b, side, 1);
        blur(b, a, side, side);
        for (int q = 0; q < side * side; ++q) {
            if (!g[q]) continue;
            float delta = std::clamp(a[q].sum / a[q].mass, -8.f, 8.f);
            float p = std::nearbyint((g[q] + delta) * 4) / 4;
            if (p > 0 && p <= 4 * (depth - 1)) g[q] = p;
        }
        moved[j] = 1;
    }
    return 1;
} catch (...) {
    return 0;
}
