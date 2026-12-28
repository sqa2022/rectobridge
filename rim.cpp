// Predict short missing borders from the UV grid, then halve the grid spacing.
// All gates are relative to the physical pitch of an input edge.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define ABI extern "C" __declspec(dllexport)
#else
#define ABI extern "C"
#endif

namespace {
struct Point {
    float x, y, z;
    bool valid() const { return z > 0; }
    Point operator+(Point p) const { return {x+p.x, y+p.y, z+p.z}; }
    Point operator-(Point p) const { return {x-p.x, y-p.y, z-p.z}; }
    Point operator*(float a) const { return {x*a, y*a, z*a}; }
};
static_assert(sizeof(Point) == 3*sizeof(float));
constexpr Point hole{-1,-1,-1};
float dot(Point a, Point b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
float norm2(Point a) { return dot(a,a); }
Point cross(Point a, Point b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

// Each direction votes from two existing nodes. Reject a lone extrapolation,
// opposing fronts and points that would make a short circuit to a neighbour.
Point predict(const Point* q, int w, float pitch2) {
    int step[] = {1,w,-1,-w,1+w,1-w,-1+w,-1-w};
    Point sum{}, votes[8];
    int n=0;
    for (int i=0; i<8; ++i) {
        Point a=q[step[i]], b=q[2*step[i]];
        if (!a.valid() || !b.valid()) continue;
        float d=norm2(a-b)/(i<4 ? pitch2 : 2*pitch2);
        if (d < 0.39f || d > 2.25f) continue;
        votes[n++]=a+(a-b);
        sum=sum+votes[n-1];
    }
    if (n<2) return hole;
    Point mean=sum*(1.f/n);
    sum={};
    int kept=0;
    for (int j=0; j<n; ++j) {
        if (norm2(votes[j]-mean) > 0.25f*pitch2) continue;
        sum=sum+votes[j];
        ++kept;
    }
    if (kept<2 || 2*kept<n) return hole;
    Point p=sum*(1.f/kept);
    if (p.x<=0 || p.y<=0 || !p.valid()) return hole;
    bool adjacent=false;
    for (int i=0; i<4; ++i) {
        Point a=q[step[i]];
        if (!a.valid()) continue;
        adjacent=true;
        float d=norm2(p-a)/pitch2;
        if (d<0.25f || d>2.25f) return hole;
    }
    return adjacent ? p : hole;
}

void extend(std::vector<Point>& g, int h, int w, float pitch2, uint8_t* added, int pass) {
    // Propose simultaneously, then veto any newly formed edge or quad
    // inconsistent with its grid. No new point can vote in its own pass.
    auto next=g;
    for (int y=2; y<h-2; ++y)
        for (int j=y*w+2; j<(y+1)*w-2; ++j) {
            if (g[j].valid()) continue;
            if (!(g[j-1].valid() || g[j+1].valid() || g[j-w].valid() || g[j+w].valid())) continue;
            next[j]=predict(g.data()+j,w,pitch2);
        }
    for (int y=2; y<h-2; ++y)
        for (int j=y*w+2; j<(y+1)*w-2; ++j) {
            if (g[j].valid() || !next[j].valid()) continue;
            bool ok=true;
            int step[]={1,w,-1,-w,1};
            for (int k=0; k<4; ++k) {
                int a=step[k], b=step[k+1];
                Point x=next[j+a], c=next[j+a+b], z=next[j+b];
                if (!x.valid()) continue;
                float d=norm2(x-next[j])/pitch2;
                if (d<0.25f || d>2.25f) ok=false;
                if (z.valid() && c.valid()) {
                    Point n=cross(x-next[j],z-next[j]), m=cross(z-c,x-c);
                    if (dot(m,n)<0.12f*pitch2*pitch2) ok=false;
                }
            }
            if (ok) { g[j]=next[j]; added[j]=uint8_t(pass); }
        }
}

// Restore curvature attenuated by the coarse sampling. Move in the local
// normal only, taper on abrupt bends and keep the rim fixed.
void detail(std::vector<Point>& g, int h, int w, float pitch) {
    auto old=g;
    for (int y=1; y<h-1; ++y)
        for (int j=y*w+1; j<(y+1)*w-1; ++j) {
            const Point* p=old.data()+j;
            if (!p->valid()) continue;
            Point residual{};
            bool good=true;
            for (int a : {1,-1,w,-w}) {
                float d=norm2(*p-p[a]);
                if (!p[a].valid() || d<0.49f*pitch*pitch || d>1.69f*pitch*pitch) good=false;
                residual=residual+(*p-p[a]);
            }
            if (!good) continue;
            Point n=cross(p[1]-p[-1],p[w]-p[-w]);
            float len=std::sqrt(norm2(n));
            if (len<2*pitch*pitch) continue;
            n=n*(1/len);
            float u=dot(residual,n)*(0.2f/pitch);
            g[j]=*p+n*(pitch*u/(1+64*u*u));
        }
}

Point midpoint(const Point* a, int stride, bool cubic, float pitch2) {
    if (!a->valid() || !a[stride].valid()) return hole;
    Point mid=(*a+a[stride])*.5f;
    if (!cubic || !a[-stride].valid() || !a[2*stride].valid()) return mid;
    Point delta=((*a-a[-stride])+(a[stride]-a[2*stride]))*(1.f/16);
    return norm2(delta)<pitch2/64 ? mid+delta : mid;
}
}

ABI int refine_grid(const Point* input, int h, int w, float pitch, int steps,
                    int cubic, int sharpen, Point* out, uint8_t* added) try {
    if (!input || !out || !added || h<2 || w<2 || h>32000 || w>32000 ||
        h*w>32000000 || !(pitch>0 && pitch<1000) || steps<0 || steps>3) return 0;
    std::vector<Point> g(input,input+h*w);
    std::fill(added,added+h*w,0);
    for(int i=1; i<=steps; ++i) extend(g,h,w,pitch*pitch,added,i);
    if (sharpen) detail(g,h,w,pitch);
    int width=2*w-1;
    for(int y=0; y<h; ++y) {
        Point* row=out+2*y*width;
        for(int x=0; x<w; ++x) {
            const Point* a=g.data()+y*w+x;
            row[2*x]=*a;
            if (x+1<w)
                row[2*x+1]=midpoint(a,1,cubic && x>0 && x+2<w,pitch*pitch);
        }
    }
    for (int y=0; y<h-1; ++y)
        for (int j=2*y*width; j<(2*y+1)*width; ++j)
            out[j+width]=midpoint(out+j,2*width,cubic && y>0 && y+2<h,pitch*pitch);
    return 1;
} catch (...) { return 0; }
