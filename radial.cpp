// RectoBridge. CPU kernels for radial tracing. All distances use level-zero voxels.
// Build instructions and the layout of the packed mask are in RADIAL.md.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define RB_PUBLIC extern "C" __declspec(dllexport)
#else
#define RB_PUBLIC extern "C"
#endif

namespace {
struct Sample {
    int offset;
    float x, y;
};
constexpr double tau = 6.283185307179586;
}

// Bilinear sampling of a slab in ZYX order. Precompute XY addresses just once.
// A zero in the input mask means no support. Leave outside samples at zero.
RB_PUBLIC int reslice(const uint8_t* volume, int depth, int ny, int nx,
                      double cx, double cy, int angles, int radii, int scale,
                      uint8_t* packed) try {
    if (!volume || !packed || depth < 1 || nx < 2 || ny < 2 || scale < 1 ||
        angles < 1 || radii < 8 || radii % 8 ||
        int64_t(angles)*radii > INT32_MAX || int64_t(nx)*ny > INT32_MAX ||
        !(cx >= 0 && cx < nx-1 && cy >= 0 && cy < ny-1)) return 0;
    std::vector<Sample> samples(angles*radii);
    std::vector<int> length(angles);
    for (int k = 0; k < angles; ++k) {
        double t = k * (tau / angles);
        double dx = std::sin(t) / scale, dy = std::cos(t) / scale;
        int r = 0;
        for (; r < radii; ++r) {
            double x = cx + r*dx, y = cy + r*dy;
            int i = int(std::floor(x)), j = int(std::floor(y));
            if (i < 0 || i >= nx-1 || j < 0 || j >= ny-1) break;
            samples[k*radii+r] = {j*nx+i, float(x-i), float(y-j)};
        }
        length[k] = r;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(depth > 3)
#endif
    for (int z = 0; z < depth; ++z) {
        auto out = packed + int64_t(z)*angles*(radii/8);
        auto plane = volume + int64_t(z)*ny*nx;
        std::fill_n(out, angles*(radii/8), 0);
        for (int k = 0; k < angles; ++k) {
            int end = k*radii + length[k];
            for (int j = k*radii; j < end; ++j) {
                auto a = samples[j];
                auto p = plane + a.offset;
                float u = p[0] + a.x*(p[1]-p[0]);
                float v = p[nx] + a.x*(p[nx+1]-p[nx]);
                out[j/8] |= uint8_t(u + a.y*(v-u) >= 127.5f) << (7-j%8);
            }
        }
    }
    return 1;
} catch (...) {
    return 0;
}

namespace {
struct Peak {
    uint16_t r;  // twice the radius, so even-width runs have an exact centre
    uint8_t width;
};
struct Node {
    int site;
    Peak peak;
    int edge[2] = {-1, -1};  // right and down
    uint8_t cost[2] = {255, 255};
};

int runs(const uint8_t* line, int n, Peak* out) {
    int start = -1, count = 0;
    for (int i = 0; i < n/8; ++i) {
        unsigned v = line[i];
        if (!v && start == -1) continue;
        for (int j = 0; j < 8; ++j) {
            int pos = 8*i+j;
            if (v & (128 >> j)) {
                if (start == -1) start = pos;
            } else if (start >= 0) {
                int width = pos - start;
                if (width <= 20) out[count++] = {uint16_t(start+pos-1), uint8_t(width)};
                start = -1;
            }
        }
    }
    // A run crossing the outer radial boundary has no measured centre.
    return count;
}

// Compare two neighbouring rays against the ray halfway between them. Keep
// only mutual best matches. All three peak lists are ordered by radius.
void match(std::vector<Node>& nodes, int axis, int first, int stop, int dest, int end,
           const Peak* middle, int count) {
    if (!count || first == stop || dest == end) return;
    std::vector<int> reverse(end-dest, -1), score(end-dest, 255);
    int low = dest, base = 0;
    for (int i = first; i < stop; ++i) {
        Peak a = nodes[i].peak;
        int r = a.r;
        while (low < end && nodes[low].peak.r < r-52) ++low;
        while (base < count && middle[base].r < r-33) ++base;
        int b = base;
        for (int j = low; j < end; ++j) {
            Peak c = nodes[j].peak;
            if (c.r > r+52 || b == count) break;
            while (b+1 < count && middle[b].r + middle[b+1].r < c.r+r) ++b;
            int residual = std::abs(2*middle[b].r - r - c.r);
            if (residual > 12) continue;
            int width = std::abs(a.width-c.width) + std::abs(a.width+c.width-2*middle[b].width)/2;
            int cost = 4*residual + std::abs(c.r-r) + 2*width;
            if (cost < nodes[i].cost[axis]) {
                nodes[i].cost[axis] = uint8_t(cost);
                nodes[i].edge[axis] = j;
            }
            if (cost < score[j-dest]) {
                score[j-dest] = cost;
                reverse[j-dest] = i;
            }
        }
    }
    for (int i = first; i < stop; ++i) {
        int j = nodes[i].edge[axis];
        if (j >= 0 && reverse[j-dest] != i) nodes[i].edge[axis] = -1;
    }
}

// Small charts use a sparse index. A bitmap keeps the memory cost of
// winding-sized charts independent of the number of peaks on the sheet.
class Sites {
    std::unordered_set<int> sparse;
    std::vector<uint64_t> bits;

public:
    void insert(int site, int extent) {
        if (bits.empty()) {
            sparse.insert(site);
            if (sparse.size() < 64 || sparse.size()*128 < size_t(extent)) return;
            bits.resize((extent+63)/64);
            for (int s : sparse) bits[s/64] |= uint64_t(1) << (s%64);
            std::unordered_set<int>().swap(sparse);
        } else {
            bits[site/64] |= uint64_t(1) << (site%64);
        }
    }

    bool has(int site) const {
        if (bits.empty()) return sparse.count(site);
        return (bits[site/64] >> (site%64)) & 1;
    }
};

// A chart contains at most one peak per (z, angle). Check the smaller set
// against the larger before joining. Tiny sets need only a linked list.
class Charts {
    int extent;
    const std::vector<Node>& nodes;
    std::vector<int> parent;  // roots hold negative sizes
    std::vector<int> next;
    std::vector<std::unique_ptr<Sites>> sites;

    int root(int i) {
        int a = i;
        while (parent[a] >= 0) a = parent[a];
        while (i != a) {
            int j = parent[i];
            parent[i] = a;
            i = j;
        }
        return a;
    }

    bool has(int chart, int site) const {
        if (sites[chart]) return sites[chart]->has(site);
        for (int j = chart; j >= 0; j = next[j])
            if (nodes[j].site == site) return true;
        return false;
    }

public:
    Charts(const std::vector<Node>& p, int extent)
        : extent(extent), nodes(p), parent(p.size(), -1), next(p.size(), -1), sites(p.size()) {}

    void join(int a, int b) {
        a = root(a);
        b = root(b);
        if (a == b) return;
        if (parent[a] > parent[b]) std::swap(a, b);
        int end = b;
        for (int i = b; i >= 0; i = next[i]) {
            if (has(a, nodes[i].site)) return;
            end = i;
        }
        if (parent[a] + parent[b] <= -16) {
            if (!sites[a]) {
                sites[a] = std::make_unique<Sites>();
                for (int i = a; i >= 0; i = next[i]) sites[a]->insert(nodes[i].site, extent);
            }
            for (int i = b; i >= 0; i = next[i]) sites[a]->insert(nodes[i].site, extent);
        }
        sites[b].reset();
        parent[a] += parent[b];
        parent[b] = a;
        next[end] = next[a];
        next[a] = b;
    }

    int write(int minimum, int capacity, int32_t* out) const {
        int count = 0;
        for (int i = 0; i < int(nodes.size()); ++i) {
            if (parent[i] > -minimum) continue;
            for (int j = i; j >= 0; j = next[j]) {
                if (count >= capacity) return -2;
                *out++ = i;
                *out++ = nodes[j].site;
                *out++ = nodes[j].peak.r;
                ++count;
            }
        }
        return count;
    }
};

void assemble(const std::vector<Node>& p, Charts& charts, int limit) {
    // Right-then-down should find the same peak as down-then-right.
    std::vector<std::array<uint8_t, 2>> squares(p.size(), {0, 0});
    for (int i = 0; i < int(p.size()); ++i) {
        int a = p[i].edge[0], b = p[i].edge[1];
        if (a < 0 || b < 0 || p[a].edge[1] < 0 || p[a].edge[1] != p[b].edge[0]) continue;
        ++squares[i][0];
        ++squares[i][1];
        ++squares[a][1];
        ++squares[b][0];
    }
    std::vector<std::vector<int>> bins(limit + 1);
    for (int i = 0; i < int(p.size()); ++i) {
        for (int d = 0; d < 2; ++d) {
            if (p[i].edge[d] < 0) continue;
            int cost = p[i].cost[d] + (2-squares[i][d])*21;
            if (cost <= limit) bins[cost].push_back(2*i+d);
        }
    }
    for (const auto& bin : bins)
        for (int id : bin) charts.join(id/2, p[id/2].edge[id%2]);
}
} // namespace

// Even rows and columns of the packed grid supply the nodes. Odd positions
// carry midpoint evidence. The angular seam stays open like a cut in paper.
RB_PUBLIC int collect(const uint8_t* packed, int h, int w, int n, int limit,
                      int minimum, int capacity, int32_t* out) try {
    if (!packed || !out || h < 1 || w < 1 || int64_t(h)*w > INT32_MAX/2 ||
        n < 8 || n % 8 || n > 32768 || minimum < 1 || limit < 0 || limit > 255)
        return -1;
    std::vector<Peak> modes(n);
    std::vector<Node> nodes;
    nodes.reserve(std::min(int64_t(h)*w*48, int64_t(32000000)));
    std::vector<int> start(h*w+1);
    auto line = [=](int y, int x) {
        return packed + (int64_t(y)*(2*w)+x)*(n/8);
    };
    for (int s = 0; s < h*w; ++s) {
        start[s] = int(nodes.size());
        int k = runs(line(2*(s/w), 2*(s%w)), n, modes.data());
        if (nodes.size() + k > INT32_MAX/2) return -1;
        for (int j = 0; j < k; ++j) nodes.push_back({s, modes[j]});
    }
    start.back() = int(nodes.size());
    for (int s = 0; s < h*w; ++s) {
        int x = s%w, y = s/w;
        for (int d = 0; d < 2; ++d) {
            if (d == 0 ? x+1 == w : y+1 == h) continue;
            int to = s + (d ? w : 1);
            int count = runs(line(2*y+d, 2*x+1-d), n, modes.data());
            match(nodes, d, start[s], start[s+1], start[to], start[to+1], modes.data(), count);
        }
    }
    Charts charts(nodes, h*w);
    assemble(nodes, charts, limit);
    return charts.write(minimum, capacity, out);
} catch (...) {
    return -1;
}
