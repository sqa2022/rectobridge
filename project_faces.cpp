// Intersect the integer lattice of a neighbour with a projected TIFXYZ grid.
#include <algorithm>
#include <cmath>
#include <limits>

#ifdef _WIN32
#define MESH_API extern "C" __declspec(dllexport)
#else
#define MESH_API extern "C"
#endif

namespace {
void raster(const float* a, const float* b, const float* c,
            int h, int w, float* depth) {
    const float x1 = b[0] - a[0], x2 = c[0] - a[0];
    const float y1 = b[1] - a[1], y2 = c[1] - a[1];
    const float det = x1 * y2 - x2 * y1;
    if (std::abs(det) < 0.35f) return;

    constexpr float eps = 1.e-5f;
    const int xlo = std::max(0, int(std::ceil(std::min({a[0], b[0], c[0]}) - eps)));
    const int xhi = std::min(w - 1, int(std::floor(std::max({a[0], b[0], c[0]}) + eps)));
    const int ylo = std::max(0, int(std::ceil(std::min({a[1], b[1], c[1]}) - eps)));
    const int yhi = std::min(h - 1, int(std::floor(std::max({a[1], b[1], c[1]}) + eps)));
    for (int y = ylo; y <= yhi; ++y) {
        for (int x = xlo; x <= xhi; ++x) {
            const float u = ((x - a[0]) * y2 - (y - a[1]) * x2) / det;
            const float v = ((y - a[1]) * x1 - (x - a[0]) * y1) / det;
            if (u < -eps || v < -eps || u + v > 1.0f + eps) continue;
            const float z = a[2] + (b[2] - a[2]) * u + (c[2] - a[2]) * v;
            // NaN is unseen. Infinity records incompatible intersections.
            float& slot = depth[y * w + x];
            if (std::isnan(slot)) {
                slot = z;
            } else if (std::abs(slot - z) > 0.02f) {
                slot = std::numeric_limits<float>::infinity();
            }
        }
    }
}
}  // namespace

MESH_API void project_faces(const float* xyz, int rows, int cols,
                            int height, int width, float* depth) {
    for (int r = 1; r < rows; ++r) {
        for (int col = 1; col < cols; ++col) {
            const float* a = xyz + 3 * ((r - 1) * cols + col - 1);
            const float* b = a + 3 * cols;
            const float* d = a + 3;
            const float* e = b + 3;
            if (!std::isfinite(a[2]) || !std::isfinite(b[2]) ||
                !std::isfinite(d[2]) || !std::isfinite(e[2])) continue;
            raster(a, b, e, height, width, depth);
            raster(a, e, d, height, width, depth);
        }
    }
}
