// A panel boundary is a storage detail. Work in global (height, turn * angles + ray).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#define RB extern "C" __declspec(dllexport)
#else
#define RB extern "C"
#endif

namespace {
struct Plane {
    const uint8_t* mask;
    int nx, ny;
    // The original mask is binary. Match radial.cpp's bilinear threshold.
    bool on(int i, int j) const {
        return mask[j*((nx+7)/8)+i/8] & (128U >> (i%8));
    }
    bool supports(double x, double y) const {
        if (!(x >= 0 && x < nx-1 && y >= 0 && y < ny-1)) return false;
        int i = int(x), j = int(y);
        x -= i;
        y -= j;
        double u = (1-x)*on(i,j) + x*on(i+1,j);
        double v = (1-x)*on(i,j+1) + x*on(i+1,j+1);
        return (1-y)*u + y*v >= 0.5;
    }
};

// Estimate a missing radius (eighth voxels) from up to four directed
// tangents and two centred differences. Test support before accepting.
int candidate(const uint16_t* p, int x, int y, int w, int h, int dz, Plane plane,
              double cx, double cy, double dx, double dy, int scale) {
    int step = std::min(dz+4,18)*8, tol = scale*8+16;
    int lo = 8, hi = 65535, n = 0, sum = 0;
    auto vote = [&](int r, int d) {
        lo = std::max(lo,r-d);
        hi = std::min(hi,r+d);
        sum += r;
        ++n;
    };
    for (int k : {1,-1,w,-w}) {
        if (!p[k]) continue;
        lo = std::max(lo,p[k]-step);
        hi = std::min(hi,p[k]+step);
        if (p[2*k]) vote(2*p[k]-p[2*k],tol);
        if (k>0 && p[-k]) vote((p[k]+p[-k]+1)/2,tol/2);
    }
    // A straight slit can run the full height. Look across up to five
    // missing samples, never extending the tangent into an open edge.
    for (int k : {1,-1,w,-w}) {
        if (!p[-k] || p[k]) continue;
        int room = k==1 ? w-1-x : k==-1 ? x : k==w ? h-1-y : y;
        for (int j=2; j<=std::min(room,5); ++j) {
            if (!p[j*k]) continue;
            int delta=int(p[j*k])-p[-k];
            if (std::abs(delta) > step*(j+1)) return 0;
            vote(p[-k]+delta/(j+1),tol/2);
            if (room>j && p[(j+1)*k]) {
                int bend = int(p[(j+1)*k])-p[j*k]-delta/(j+1);
                if (std::abs(bend)>tol) return 0;
            }
            break;
        }
    }
    if (lo>hi || n<2) return 0;
    // Reject a diagonal tear even when axial neighbours agree.
    for (int k : {w+1,w-1,-w+1,-w-1}) {
        if (!p[k]) continue;
        lo = std::max(lo,p[k]-step*2);
        hi = std::min(hi,p[k]+step*2);
    }
    int mid = (sum+n/2)/n;
    for (int d=0; d<=tol; d+=4) {
        for (int r : {mid-d,mid+d}) {
            if (r>=lo && r<=hi && plane.supports(cx+r*dx,cy+r*dy)) return r;
        }
    }
    return 0;
}
}

// Sweep isolated checkerboard colours. Cardinal neighbours never change in
// the current colour, earlier rays on this row are included in the order test.
RB int mend(uint16_t* data, uint8_t* added, int height, int w, int angles, int dz,
            const uint8_t* mask, int nx, int ny, int start, int rows,
            double cx, double cy, int scale, int passes) try {
    if (!data || !added || !mask || height<1 || w<5 || angles<4 || w%angles ||
        rows<1 || start<0 || int64_t(start)+rows>height || nx<2 || ny<2 ||
        int64_t(nx)*ny>INT32_MAX || w>1000000 || dz<1 || dz>192 ||
        (scale!=2 && scale!=4) || passes<1 || passes>32) return 0;
    std::vector<double> dx(angles),dy(angles);
    for (int i=0; i<angles; ++i) {
        double t=6.283185307179586*i/angles;
        dx[i]=std::sin(t)/(8*scale);
        dy[i]=std::cos(t)/(8*scale);
    }
    for (int pass=1; pass<=passes; ++pass) {
        int count=0;
        for (int colour=0; colour<4; ++colour) {
            // Four colours keep diagonal neighbours read-only as well.
            for (int y=std::max(start,2); y<std::min(start+rows,height-2); ++y) {
                if (y%2!=colour/2) continue;
                Plane plane{mask+int64_t(y-start)*ny*((nx+7)/8),nx,ny};
                auto row = data+int64_t(y)*w;
                for (int x=2+colour%2; x<w-2; x+=2) {
                    auto p=row+x;
                    if (*p || !(p[-1] || p[1] || p[w] || p[-w])) continue;
                    int k=x%angles;
                    int r=candidate(p,x,y,w,height,dz,plane,cx/scale,cy/scale,dx[k],dy[k],scale);
                    if (!r) continue;
                    int a=x-angles,b=x+angles;
                    while (a>=0 && !row[a]) a-=angles;
                    while (b<w && !row[b]) b+=angles;
                    if ((a>=0 && r<row[a]+40) || (b<w && r+40>row[b])) continue;
                    *p=uint16_t(r);
                    added[int64_t(y)*w+x]=uint8_t(pass);
                    ++count;
                }
            }
        }
        if (!count) break;
    }
    return 1;
} catch (...) { return 0; }

// Two Euclidean triangles per valid quadrilateral. In local coordinates
// the left and right edges run along rays at 0 and 2*pi/angles.
RB int face_area(const uint16_t* r, int h, int w, int angles, int dz, double* out) {
    if (!r || !out || h<2 || w<2 || angles<4 || dz<1) return 0;
    double s=std::sin(6.283185307179586/angles),c=std::cos(6.283185307179586/angles);
    auto triangle = [&](double a, double b, double d) {
        double x=b*c-d,y=b*s,k=y*(d-a);
        return std::sqrt((x*x+y*y)*dz*dz+k*k);
    };
    for (int y=0;y<h-1;++y) {
        for (int x=0;x<w-1;++x,++out) {
            auto p=r+int64_t(y)*w+x;
            if (!p[0] || !p[1] || !p[w] || !p[w+1]) { *out=0; continue; }
            *out=0.5*(triangle(p[0]/8.,p[w+1]/8.,p[w]/8.)+
                      triangle(p[w+1]/8.,p[0]/8.,p[1]/8.));
        }
    }
    return 1;
}
