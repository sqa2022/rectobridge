// Measure the local thickness along a mesh normal in half-resolution M7.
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
constexpr int block=192;
struct Volume {
    const uint8_t* bits;
    const int32_t* index;
    int nz,ny,nx,count;
    // Only interpolate within one brick. Leave ambiguous boundary stencils alone.
    double value(double x,double y,double z) const {
        if (!(x>=0 && x<block*nx && y>=0 && y<block*ny && z>=0 && z<block*nz)) return -1;
        int i=int(x),j=int(y),k=int(z);
        int id=index[(k/block*ny+j/block)*nx+i/block];
        if (id<0 || id>=count || i%block==block-1 || j%block==block-1 || k%block==block-1)
            return -1;
        int off=((k%block)*block+j%block)*block+i%block;
        auto b=bits+int64_t(id)*block*block*block/8;
        double u=x-i,v=y-j,w=z-k;
        auto on=[&](int t) {return int((b[t/8]>>(7-t%8))&1);};
        auto row=[&](int t){return (1-u)*on(t)+u*on(t+1);};
        auto plane=[&](int t){return (1-v)*row(t)+v*row(t+block);};
        return (1-w)*plane(off)+w*plane(off+block*block);
    }
};
struct Point {
    float x,y,z;
    Point operator-(Point b) const{return {x-b.x,y-b.y,z-b.z};}
    Point operator*(float a) const{return {x*a,y*a,z*a};}
    float length() const{return std::sqrt(x*x+y*y+z*z);}
    Point cross(Point p)const{return {y*p.z-z*p.y,z*p.x-x*p.z,x*p.y-y*p.x};}
};
static_assert(sizeof(Point)==sizeof(float)*3,"packed xyz required");

Point step(const Volume& vol,const Point* p,int w) {
    if (p->z<=0 || p[-1].z<=0 || p[1].z<=0 || p[-w].z<=0 || p[w].z<=0) return {};
    Point u=p[1]-p[-1],v=p[w]-p[-w];
    Point n=u.cross(v);
    float mag=n.length();
    if (mag<32 || u.length()>32 || v.length()>32) return {};
    n=n*(1/mag);
    double val[9];
    for (int j=-4;j<=4;++j) {
        val[j+4]=vol.value(p->x*.5+j*n.x,p->y*.5+j*n.y,p->z*.5+j*n.z);
        if (val[j+4]<0) return {};
    }
    // Distinct peaks count as distinct sheets. Require two observable edges.
    int first=-1,last=-1;
    for (int j=0;j<9;++j) {
        if (val[j]<.5) continue;
        if (first<0) first=j;
        else if (j!=last+1) return {};
        last=j;
    }
    if (first<1 || last>7 || last-first>=5) return {};
    // Two thin walls sampled exactly half a voxel out of phase can give
    // four consecutive 0.5 values. Check the valley before accepting them.
    for (int j=first;j<last;++j) {
        if (val[j]!=.5 || val[j+1]!=.5) continue;
        const double u=j-3.5;
        if (vol.value(p->x*.5+u*n.x,p->y*.5+u*n.y,p->z*.5+u*n.z)<.5) return {};
    }
    double left=first-(val[first]-.5)/(val[first]-val[first-1]);
    double right=last+(val[last]-.5)/(val[last]-val[last+1]);
    double centre=left+right-8;
    if (std::abs(centre)>3.5) return {};
    return n*float(centre);
}
}
RB int contact(const uint8_t* bits,const int32_t* keys,int nz,int ny,int nx,int count,
               const Point* src,int h,int w,Point* out) try {
    if (!bits || !keys || !src || !out || src==out || std::min({nx,ny,nz,count})<1 ||
        std::max({nx,ny,nz})>1024 || h<3 || w<3 || int64_t(h)*w>32000000) return 0;
    Volume vol{bits,keys,nz,ny,nx,count};
    std::vector<Point> field(h*w);
    for (int y=1;y<h-1;++y)
        for (int x=1;x<w-1;++x)
            field[y*w+x]=step(vol,src+y*w+x,w);
    for (int y=1;y<h-1;++y) for(int x=1;x<w-1;++x) {
        int j=y*w+x;
        Point d=field[j];
        if (d.length()==0) continue;
        for (int k : {1,-1,w,-w}) {
            if ((d-field[j+k]).length()>2.5f) { d={}; break; }
        }
        // The source still contributes one quarter of the position.
        out[j]=src[j]-d*(-.75f);
    }
    return 1;
} catch (...) {return 0;}
