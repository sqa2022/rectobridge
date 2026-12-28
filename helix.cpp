// Local ordering and mask-supported repairs for a radial helix.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <climits>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

namespace {
constexpr int max_turns = 128;
constexpr float spacing = 5;

// Keep a sample iff every longest well-spaced subsequence contains it.
// For a tied pair this rejects both alternatives. One outlier cannot
// veto the entire set of turns beyond it.
int filter_ray(float* ray, int turns, int stride) {
    int index[max_turns], left[max_turns], right[max_turns];
    int choices[max_turns+1] = {};
    float r[max_turns];
    int n = 0;
    for (int i = 0; i < turns; ++i) {
        if (ray[i*stride] <= 0) continue;
        index[n] = i*stride;
        r[n++] = ray[i*stride];
    }
    int best = 0;
    for (int j = 0; j < n; ++j) {
        left[j] = 1;
        for (int i = 0; i < j; ++i)
            if (r[i]+spacing <= r[j]) left[j] = std::max(left[j], left[i]+1);
        best = std::max(best, left[j]);
    }
    if (best == n) return 0;
    for (int i = n-1; i >= 0; --i) {
        right[i] = 1;
        for (int j = n-1; j > i; --j)
            if (r[i]+spacing <= r[j]) right[i] = std::max(right[i], right[j]+1);
        if (left[i]+right[i] == best+1) ++choices[left[i]];
    }
    int removed = 0;
    for (int i = 0; i < n; ++i) {
        if (left[i]+right[i] == best+1 && choices[left[i]] == 1) continue;
        ray[index[i]] = 0;
        ++removed;
    }
    return removed;
}

// A new vertex must sit on the mask and agree with every available
// centred or one-sided second difference through that vertex.
float propose(const float* p, int x, int w, int angles, const uint8_t* ray, int n) {
    float lo = 1, hi = float(n-1), sum = 0;
    int votes = 0, neighbours = 0;
    auto vote = [&](float prediction, float margin) {
        lo = std::max(lo, prediction-margin);
        hi = std::min(hi, prediction+margin);
        sum += prediction;
        ++votes;
    };
    for (int k : {1,-1,w,-w}) {
        if (p[k] <= 0) continue;
        ++neighbours;
        lo = std::max(lo, p[k]-12);
        hi = std::min(hi, p[k]+12);
        if (p[2*k] > 0) vote(2*p[k]-p[2*k], 4);
        if (k > 0 && p[-k] > 0) vote(0.5f*(p[k]+p[-k]), 2);
    }
    if (votes < 2 || neighbours < 2 || lo > hi) return 0;
    for (int j = x-angles; j >= 0; j -= angles) {
        if (p[j-x] <= 0) continue;
        lo = std::max(lo, p[j-x]+spacing);
        break;
    }
    for (int j = x+angles; j < w; j += angles) {
        if (p[j-x] <= 0) continue;
        hi = std::min(hi, p[j-x]-spacing);
        break;
    }
    float result = 0, cost = 3.1f;
    for (int r = int(std::ceil(lo)); r <= hi; ++r) {
        if (!(ray[r/8] & (128 >> (r%8)))) continue;
        float error = std::abs(r-sum/votes);
        if (error < cost) {
            cost = error;
            result = float(r);
        }
    }
    return result;
}
} // namespace

// Layout: turns x rows x angles, contiguous.
EXPORT int ordered(float* data, int turns, int stride) {
    if (!data || turns < 1 || turns > max_turns || stride < 1 || stride > INT_MAX/turns)
        return -1;
    int removed = 0;
    for (int i = 0; i < stride; ++i) removed += filter_ray(data+i, turns, stride);
    return removed;
}

// Layout: rows x (turns*angles). One packed radial mask per (row, angle).
EXPORT int complete(float* data, int h, int w, int angles, const uint8_t* mask, int n) {
    if (!data || !mask || angles < 4 || angles > 16384 || h < 1 ||
        w < angles || w%angles || w/angles > max_turns || h > INT_MAX/w ||
        n < 8 || n > 32768 || n%8) return -1;
    int count = 0;
    for (int pass = 0; pass < 8; ++pass) {
        int before = count;
        for (int color = 0; color < 2; ++color) {
            for (int y = 2; y < h-2; ++y) {
                for (int x = 2+(color+y+pass)%2; x < w-2; x += 2) {
                    float* p = data + y*w+x;
                    if (*p > 0 || !(p[1] || p[-1] || p[w] || p[-w])) continue;
                    const auto* ray = mask + (int64_t(y)*angles + x%angles)*(n/8);
                    *p = propose(p, x, w, angles, ray, n);
                    if (*p > 0) ++count;
                }
            }
        }
        if (before == count) break;
    }
    return count;
}
