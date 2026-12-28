// Trilinear reads from a sparse 192^3 binary block table, one bit per voxel.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define ABI extern "C" __declspec(dllexport)
#else
#define ABI extern "C"
#endif

namespace {
struct Field {
    const uint8_t* blocks;
    const int32_t* index;
    int nx,ny,nz;
    float pitch;

    int at(int x, int y, int z) const {
        int i=index[((z/192)*ny+y/192)*nx+x/192];
        if (i < 0) return 0;
        size_t loc=((size_t(i)*192+z%192)*192+y%192)*24+(x%192)/8;
        return (blocks[loc] >> (7-(x%8))) & 1;
    }
    float operator()(float x, float y, float z) const {
        x /= pitch; y /= pitch; z /= pitch;
        if (!(x>=0 && y>=0 && z>=0 && x<nx*192-1 && y<ny*192-1 && z<nz*192-1))
            return 0;
        int u=int(x), v=int(y), w=int(z);
        x-=u; y-=v; z-=w;
        auto line=[&](int j,int k){
            return (1-x)*at(u,j,k)+x*at(u+1,j,k);
        };
        auto plane=[&](int k){
            return (1-y)*line(v,k)+y*line(v+1,k);
        };
        return (1-z)*plane(w)+z*plane(w+1);
    }
};
}

ABI int profiles(const uint8_t* data, const int32_t* index, int nx,int ny,int nz,
                 int count,int scale,const float* points,const float* normals,
                 int n, int half, int step, uint8_t* output) {
    if (!data || !index || !points || !normals || !output || n<0 ||
        nx<1 || ny<1 || nz<1 || nx>256 || ny>256 || nz>256 || count<1 ||
        scale<1 || scale>16 || half<0 || half>64 || step<1 || step>32) return 0;
    for(int i=0;i<nx*ny*nz;i++) if(index[i]>=count) return 0;
    const Field mask{data,index,nx,ny,nz,float(scale)};
    for(int i=0;i<n;i++){
        auto p=points+size_t(3)*i;
        auto v=normals+size_t(3)*i;
        for(int d=-half;d<=half;d++){
            float t=float(d*step);
            float s=mask(p[0]+v[0]*t,p[1]+v[1]*t,p[2]+v[2]*t);
            *output++=uint8_t(std::min(255.f,255*s+0.5f));
        }
    }
    return 1;
}
