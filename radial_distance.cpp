// Exact point-to-triangle distances within a fixed radius. We bin the query
// vertices once and stream over the target meshes one complete quad at a time.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define RB_PUBLIC extern "C" __declspec(dllexport)
#else
#define RB_PUBLIC extern "C"
#endif

namespace {
struct Vec {
    double x, y, z;
    explicit Vec(const float* p) : x(p[0]), y(p[1]), z(p[2]) {}
    Vec(double x, double y, double z) : x(x), y(y), z(z) {}
    Vec operator-(Vec a) const { return {x-a.x, y-a.y, z-a.z}; }
    Vec operator*(double s) const { return {x*s, y*s, z*s}; }
};

double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

double segment2(Vec r, Vec v) {
    double s = std::clamp(dot(r, v) / std::max(1e-30, dot(v, v)), 0., 1.);
    Vec d = r - v*s;
    return dot(d, d);
}

struct Triangle {
    Vec a, b, c, ab, bc, ca, n;
    double nn;
    Triangle(Vec a, Vec b, Vec c)
        : a(a), b(b), c(c), ab(b-a), bc(c-b), ca(a-c),
          n(cross(ab, c-a)), nn(dot(n,n)) {}

    double distance2(Vec p) const {
        Vec u = p-a, v = p-b, w = p-c;
        if (nn > 0 && dot(cross(ab, u), n) >= 0 && dot(cross(bc, v), n) >= 0 &&
            dot(cross(ca, w), n) >= 0) {
            double h = dot(u, n);
            return h*h/nn;
        }
        return std::min({segment2(u, ab), segment2(v, bc), segment2(w, ca)});
    }
};

constexpr int step = 16;
struct Index {
    const float* xyz;
    const int32_t* owner;
    std::vector<int> head, next;
    int origin[3], shape[3];

    Index(const float* p, const int32_t* source, int count)
        : xyz(p), owner(source), next(count) {
        int end[3] = {};
        for (int a = 0; a < 3; ++a) origin[a] = INT32_MAX;
        for (int64_t i = 0; i < int64_t(count)*3; ++i) {
            int a = i%3, cell = int(std::floor(p[i]/step));
            origin[a] = std::min(origin[a], cell);
            end[a] = std::max(end[a], cell);
        }
        int64_t size = 1;
        for (int a = 0; a < 3; ++a) {
            shape[a] = 1 + end[a] - origin[a];
            size *= shape[a];
            if (size > 100000000) throw std::bad_alloc();
        }
        head.assign(size, -1);
        for (int i = 0; i < count; ++i) {
            int b = 0;
            for (int a = 2; a >= 0; --a)
                b = b*shape[a] + int(std::floor(p[3LL*i+a]/step))-origin[a];
            next[i] = head[b];
            head[b] = i;
        }
    }

    void face(const float* a, const float* b, const float* c, const float* d,
              double limit, int id, double* best, int32_t* nearest) const {
        int lo[3], hi[3];
        double lower[3], upper[3];
        for (int k = 0; k < 3; ++k) {
            lower[k] = std::min({a[k], b[k], c[k], d[k]}) - limit;
            upper[k] = std::max({a[k], b[k], c[k], d[k]}) + limit;
            lo[k] = std::max(0, int(std::floor(lower[k]/step))-origin[k]);
            hi[k] = std::min(shape[k]-1, int(std::floor(upper[k]/step))-origin[k]);
            if (lo[k] > hi[k]) return;
        }
        Triangle t{Vec(a), Vec(b), Vec(d)}, u{Vec(a), Vec(d), Vec(c)};
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x) {
                    int cell = (z*shape[1]+y)*shape[0]+x;
                    for (int i = head[cell]; i >= 0; i = next[i]) {
                        if (owner && owner[i] == id) continue;
                        auto p = xyz + 3LL*i;
                        if (p[0] < lower[0] || p[0] > upper[0] ||
                            p[1] < lower[1] || p[1] > upper[1] ||
                            p[2] < lower[2] || p[2] > upper[2]) continue;
                        double r = std::min(t.distance2(Vec(p)), u.distance2(Vec(p)));
                        if (r <= limit*limit && r < best[i]) {
                            best[i] = r;
                            nearest[i] = id;
                        }
                    }
                }
    }
};
} // namespace

RB_PUBLIC void* make_index(const float* xyz, const int32_t* owner, int count) try {
    if (count <= 0 || !xyz) return nullptr;
    return new Index(xyz, owner, count);
} catch (...) {
    return nullptr;
}

RB_PUBLIC void free_index(void* p) {
    delete static_cast<Index*>(p);
}

RB_PUBLIC void update_index(void* p, const float* mesh, int h, int w, double limit,
                            int id, double* best, int32_t* nearest) {
    auto idx = static_cast<const Index*>(p);
    for (int y = 0; y+1 < h; ++y)
        for (int x = 0; x+1 < w; ++x) {
            auto a = mesh + (int64_t(y)*w+x)*3;
            auto b = a + 3, c = a + 3LL*w, d = c + 3;
            if (a[2] > 0 && b[2] > 0 && c[2] > 0 && d[2] > 0)
                idx->face(a, b, c, d, limit, id, best, nearest);
        }
}

// The nearest cell, rather than just a mesh number, locates a fibre crossing.
RB_PUBLIC void update_cells(void* p, const float* mesh, const uint8_t* valid,
                            int h, int w, double limit, double* best, int32_t* nearest) {
    auto idx = static_cast<const Index*>(p);
    for (int y = 0; y+1 < h; ++y)
        for (int x = 0; x+1 < w; ++x) {
            int id = y*(w-1)+x;
            if (!valid[id]) continue;
            auto a = mesh + (int64_t(y)*w+x)*3;
            auto c = a + 3LL*w;
            idx->face(a, a+3, c, c+3, limit, id, best, nearest);
        }
}
