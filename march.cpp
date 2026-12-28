// RectoBridge. Local M7 tracker. Tensors use Z, transverse column, depth.
// The seed depth is twice a mask index. The returned chart uses native voxels.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
struct Site {
    float d = 0, y = 0, x = 0;
    int gap = 99;
};
struct Volume {
    const uint8_t* p;
    int h, w, n;
    const uint8_t* ray(int i, int j) const { return p + (size_t(i) * w + j) * n; }
    // A weighted estimate of the ridge centre, clipped before the adjacent sheet.
    float sample(int i, int j, float r) const {
        auto line = ray(i, j);
        int mid = int(r + .5f);
        float mass = 0, sum = 0;
        for (int k = std::max(0, mid - 2); k <= std::min(n - 1, mid + 2); k++) {
            if (!line[k]) continue;
            float z = k - r, t = std::max(0.f, 1.f - .32f * z * z);
            sum += t * k;
            mass += t;
        }
        return mass > .10f ? sum / mass : 0.f;
    }
    float start(int i, int j, float r, Site& origin) const {
        float best = 0;
        for (int y = -3; y <= 3; ++y)
            for (int x = -3; x <= 3; ++x) {
                float score = -.04f * (x * x + y * y);
                for (int u = -2; u <= 2; ++u)
                    for (int v = -2; v <= 2; ++v) {
                        int k = int(r + .5f * (u * y + v * x) + .5f);
                        if (k < 1 || k >= n - 1) continue;
                        auto t = ray(i + u, j + v) + k;
                        score += *t ? 1.f : ((t[1] || t[-1]) ? .26f : 0.f);
                    }
                if (score > best) {
                    origin = {r, float(y), float(x), 0};
                    best = score;
                }
            }
        return best;
    }
};
struct Step {
    int a, b;
};
std::vector<Step> order(int radius) {
    std::vector<Step> steps;
    for (int i = -radius; i <= radius; i++)
        for (int j = -radius; j <= radius; j++)
            if (i || j) steps.push_back({i, j});
    std::stable_sort(steps.begin(), steps.end(), [](Step a, Step b) {
        return a.a * a.a + a.b * a.b < b.a * b.a + b.b * b.b;
    });
    return steps;
}
void walk(const Volume& v, int i, int j, float r, int radius, const std::vector<Step>& moves,
          float* out) {
    const int side = 2 * radius + 1, pitch = side + 2;
    std::vector<Site> data(pitch * pitch);
    auto center = data.data() + (radius + 1) * (pitch + 1);
    if (v.start(i, j, r, *center) < 11) return;
    for (auto [a, b] : moves) {
        int u = i + 2 * a, z = j + 2 * b;
        if (u < 0 || z < 0 || u >= v.h || z >= v.w) continue;
        auto q = center + a * pitch + b;
        float weight = 0, d = 0, y = 0, x = 0, err = 0;
        int gap = 99;
        for (int h = -1; h <= 1; ++h)
            for (int k = -1; k <= 1; ++k) {
                const auto& s = q[h * pitch + k];
                if (!s.d) continue;
                float factor = (h && k ? .6f : 1.f) / (1.f + .24f * s.gap);
                float val = s.d - h * s.y - k * s.x;
                d += factor * val;
                err += factor * val * val;
                y += factor * s.y;
                x += factor * s.x;
                weight += factor;
                gap = std::min(gap, s.gap);
            }
        if (weight < .18f) continue;
        d /= weight;
        y /= weight;
        x /= weight;
        if (d < 1 || d >= v.n - 1 || err / weight - d * d > 1.8f) continue;
        float m = v.sample(u, z, d);
        if (!m && gap >= 5) continue;
        float depth = m ? .53f * d + .47f * m : d;
        float den = 0, dy = 0, dx = 0;
        for (int h = -1; h <= 1; ++h)
            for (int k = -1; k <= 1; ++k) {
                const auto& s = q[h * pitch + k];
                if (!s.d) continue;
                float t = (depth - s.d + h * y + k * x) / (h * h + k * k);
                dy -= t * h;
                dx -= t * k;
                den += 1;
            }
        *q = {depth, std::clamp(y + .33f * dy / den, -3.f, 3.f),
              std::clamp(x + .33f * dx / den, -3.f, 3.f), m ? 0 : gap + 1};
    }
    // Relax the two sides of a gap together in alternating directions.
    for (int pass = 0; pass < 4; ++pass) {
        for (int raw = -radius; raw <= radius; ++raw)
            for (int col = -radius; col <= radius; col++) {
                int a = (pass & 1) ? -raw : raw, b = (pass & 1) ? -col : col;
                auto q = center + a * pitch + b;
                if (!q->d) continue;
                int count = 0;
                float sum = 0;
                for (int k : {1, pitch, pitch + 1, pitch - 1}) {
                    if (q[-k].d && q[k].d) {
                        sum += .5f * (q[-k].d + q[k].d);
                        count++;
                    }
                }
                if (count < 1) continue;
                float d = .3f * q->d + .7f * sum / count;
                float target = v.sample(i + 2 * a, j + 2 * b, d);
                q->d = target ? .55f * d + .45f * target : d;
            }
    }
    for (int a = -radius; a <= radius; a++)
        for (int b = -radius; b <= radius; b++) {
            auto q = center + a * pitch + b;
            if (!q->d) continue;
            float d = q->d;
            int count = 0;
            float sum = 0;
            for (int k : {1, pitch, pitch + 1, pitch - 1}) {
                if (q[-k].d && q[k].d) {
                    sum += .5f * (q[-k].d + q[k].d);
                    count++;
                }
            }
            if (count) d += .12f * (sum / count - d);
            out[(radius + a) * side + radius + b] = 4 * d;
        }
}

// Keep the face component at the seed. No extrapolated coordinate survives
// without an edge-connected path of complete quads back to the seed.
void component(const Volume& v, int i, int j, int radius, float* g, int* info) {
    int n = radius * 2 + 1, size = n * n;
    std::vector<uint8_t> cut(size), part(size);
    for (int p = 0; p < size; p++) g[p] = std::nearbyint(g[p] * 4) * .25f;
    for (int p = 0; p < size; p++) {
        if (g[p] <= 0) continue;
        for (int q : {p + 1, p + n}) {
            if (q >= size || (q == p + 1 && q % n == 0)) continue;
            if (g[q] > 0 && std::abs(g[p] - g[q]) > 18) cut[p] = cut[q] = 1;
        }
    }
    for (int p = 0; p < size; p++)
        if (cut[p]) g[p] = 0;
    std::vector<int> queue;
    auto push = [&](int k) {
        if (k >= 0 && k < size - n && k % n != n - 1 && !(part[k] & 1) && g[k] && g[k + 1] &&
            g[k + n] && g[k + n + 1]) {
            part[k] |= 1;
            queue.push_back(k);
        }
    };
    int seed = radius * (n + 1);
    for (int k : {seed, seed - 1, seed - n, seed - n - 1}) {
        push(k);
        if (!queue.empty()) break;
    }
    for (size_t k = 0; k < queue.size(); k++) {
        int p = queue[k];
        for (int d : {-1, 1, -n, n}) push(p + d);
        for (int d : {0, 1, n, n + 1}) part[p + d] |= 2;
    }
    if (queue.size() < 80) {
        std::fill_n(g, size, 0.f);
        return;
    }
    for (int p = 0; p < size; p++)
        if (!(part[p] & 2)) g[p] = 0;
    // The half-row and half-column probes lie between launch samples.
    for (int p = 0; p < size - n; p++) {
        if (p % n == n - 1 || !g[p] || !g[p + 1] || !g[p + n] || !g[p + n + 1]) continue;
        int y = i + 2 * (p / n - radius) + 1, x = j + 2 * (p % n - radius) + 1;
        const uint8_t* line = v.ray(y, x);
        int k = int(std::nearbyint((g[p] + g[p + 1] + g[p + n] + g[p + n + 1]) / 16));
        ++info[0];
        if (std::abs(y - i) <= 2 && std::abs(x - j) <= 2) continue; // initial plane
        if (k < 3 || k >= v.n - 3) continue;
        ++info[1];
        info[2] += line[k] > 0;
        info[3] += line[k - 3] > 0;
        info[4] += line[k + 3] > 0;
    }
}
} // namespace
API int march(const uint8_t* p, int h, int w, int n, const int* seeds, int count, int rad,
              float* out, int* counters) try {
    if (!counters || !p || !seeds || !out || rad < 2 || rad > 50 || h < 8 || w < 8 || n < 8 ||
        h > 4096 || w > 4096 || n > 4096 || count < 1 || count > 1024)
        return 0;
    Volume v{p, h, w, n};
    auto seq = order(rad);
    for (int s = 0; s < count; s++) {
        auto a = seeds + 3 * s;
        auto buffer = out + s * (2 * rad + 1) * (2 * rad + 1);
        std::fill_n(buffer, (2 * rad + 1) * (2 * rad + 1), 0.f);
        std::fill_n(counters + s * 5, 5, 0);
        if (a[0] < 2 || a[0] >= h - 2 || a[1] < 2 || a[1] >= w - 2 || a[2] < 2 || a[2] >= 2 * n)
            return 0;
        walk(v, a[0], a[1], .5f * a[2], rad, seq, buffer);
        if (buffer[rad * (2 * rad + 2)] > 0)
            component(v, a[0], a[1], rad, buffer, counters + 5 * s);
    }
    return 1;
} catch (...) {
    return 0;
}
