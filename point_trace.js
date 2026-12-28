/* Single-point surface growth on a local uint8 volume. No DOM or network. */
"use strict";
const PointTrace = (() => {
  const clamp = (x,lo,hi) => Math.max(lo,Math.min(x,hi));
  const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const move = (a,b,t) => [a[0]+t*b[0], a[1]+t*b[1], a[2]+t*b[2]];
  const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const length = a => Math.sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);
  const unit = v => { const r=1/Math.max(1e-9,length(v)); return [r*v[0],r*v[1],r*v[2]]; };

  function volume(bytes, shape) {
    const [w,h,d]=shape;
    if (shape.length!==3 || !shape.every(n=>Number.isInteger(n)&&n>=2) || w*h*d!==bytes.length)
      throw Error("Check the X, Y and Z dimensions of the volume.");
    const plane=w*h;
    function at(x,y,z) {
      x=clamp(x,0,w-1); y=clamp(y,0,h-1); z=clamp(z,0,d-1);
      const i=Math.min(w-2,x|0), j=Math.min(h-2,y|0), k=Math.min(d-2,z|0);
      const t=x-i, u=y-j, v=z-k, b=i+w*j+plane*k, c=b+plane;
      return (1-v)*((1-u)*(bytes[b]*(1-t)+bytes[b+1]*t)+u*(bytes[b+w]*(1-t)+bytes[b+w+1]*t))+
          v*((1-u)*(bytes[c]*(1-t)+bytes[c+1]*t)+u*(bytes[c+w]*(1-t)+bytes[c+w+1]*t));
    }
    return {bytes,shape,at};
  }


  // The structure tensor integrates local gradient directions. Saturating their
  // weights stops one very bright edge dominating all the fibres in a patch.
  function orientation(ct,seed) {
    const r=21, side=2*r+1, plane=side*side, count=side*plane;
    let a=new Float32Array(count), b=new Float32Array(count);
    const [x,y,z]=seed.map(Math.round);
    for (let i=0;i<count;i++)
      a[i]=ct.at(x+i%side-r,y+Math.floor(i/side)%side-r,z+Math.floor(i/plane)-r);
    const kernel=Array.from({length:13},(_,k)=>Math.exp(-.5*((k-6)/1.6)**2));
    const norm=kernel.reduce((v,q)=>v+q);
    for(const step of [1,side,plane]) {
      for(let i=0;i<count;i++) {
        const p=Math.floor(i/step)%side;
        let value=0;
        for(let k=0;k<13;k++) {
          let q=p+k-6;
          if(q<0) q=-q-1;
          if(q>=side) q=2*side-1-q;
          value+=kernel[k]*a[i+(q-p)*step];
        }
        b[i]=value/norm;
      }
      [a,b]=[b,a];
    }
    const tensor=Array.from({length:3},()=>[0,0,0]);
    function diff(i,k,p) {
      if(p===0) return a[i+k]-a[i];
      if(p===side-1) return a[i]-a[i-k];
      return .5*(a[i+k]-a[i-k]);
    }
    for(let i=0;i<count;i++) {
      const u=i%side, v=Math.floor(i/side)%side, t=Math.floor(i/plane);
      const g=[diff(i,1,u),diff(i,side,v),diff(i,plane,t)];
      const distance=(u-r)**2+(v-r)**2+(t-r)**2;
      const weight=Math.exp(-distance/(2*14*14))*25/(25+g[0]**2+g[1]**2+g[2]**2);
      for(let k=0;k<3;k++) for(let j=0;j<3;j++) tensor[k][j]+=weight*g[k]*g[j];
    }
    const diagonal=tensor.map((v,i)=>v[i]), trace=diagonal.reduce((x,y)=>x+y);
    if(trace<1e-3) throw Error("No CT contrast here. Pick a visible fibre.");
    const dominant=diagonal.indexOf(Math.max(...diagonal));
    let n=[0,0,0]; n[dominant]=1;
    const apply=v=>tensor.map(row=>row[0]*v[0]+row[1]*v[1]+row[2]*v[2]);
    for(let i=0;i<80;i++) n=unit(apply(n));
    const k=n.map(Math.abs).indexOf(Math.max(...n.map(Math.abs)));
    if(n[k]<0) n=n.map(x=>-x);
    const u=unit(cross(Math.abs(n[2])>.93?[1,0,0]:[0,0,1],n)), v=cross(n,u);
    return {u:unit(move(u,v,1)),v:unit(sub(v,u)),strength:length(apply(n))/trace};
  }

  function network(parameters,units) {
    const layers=[];
    let pos=0;
    for(let i=1;i<units.length;i++) {
      const m=units[i-1], n=units[i];
      const w=parameters.subarray(pos,pos+m*n); pos+=m*n;
      const bias=parameters.subarray(pos,pos+n); pos+=n;
      layers.push({w,bias,m,n});
    }
    if(parameters.length!==pos) throw Error("Incorrect model size");
    const buffers=units.map(n=>new Float32Array(n));
    return function predict(profile,mean,scale,flip) {
      const input=buffers[0];
      for(let i=0;i<input.length;i++) input[i]=(profile[flip?i+18-2*(i%19):i]-mean)*scale;
      for(let k=0;k<3;k++) {
        const {w,bias,m,n}=layers[k], a=buffers[k], b=buffers[k+1];
        b.set(bias);
        for(let i=0;i<m;i++) {
          const x=a[i]; if(x===0) continue;
          for(let j=0,t=i*n;j<n;j++) b[j]+=w[t+j]*x;
        }
        if(k<2) for(let j=0;j<n;j++) if(b[j]<0) b[j]=0;
      }
      return buffers[3].slice();
    };
  }

  // Each square on the click grid pools four CT profiles. Rotate the
  // square in its tangent plane and estimate the signed displacement.
  function snap(ct,p,frame,parameters) {
    const predict=network(parameters,[475,96,48,1]);
    const profile=new Float32Array(475);
    const n=unit(cross(frame.u,frame.v));
    let offset=0;
    for(let turn=0;turn<8;turn++) {
      const angle=turn*Math.PI/4;
      const u=move(frame.u.map(x=>x*Math.cos(angle)),frame.v,Math.sin(angle));
      const v=cross(n,u);
      profile.fill(0);
      for(let y=0;y<10;y++) for(let x=0;x<10;x++) {
        const anchor=move(move(p,u,2*x-9),v,2*y-9);
        const base=(5*(y>>1)+(x>>1))*19;
        for(let z=-9;z<=9;z++) {
          profile[base+z+9]+=.25*ct.at(anchor[0]+z*n[0],anchor[1]+z*n[1],anchor[2]+z*n[2]);
        }
      }
      let mean=0,sq=0;
      for(const x of profile){mean+=x; sq+=x*x;}
      mean/=profile.length;
      const scale=1/Math.sqrt(Math.max(16,sq/profile.length-mean*mean));
      offset+=(predict(profile,mean,scale,false)[0]-predict(profile,mean,scale,true)[0])/16;
    }
    return move(p,n,clamp(offset,-2.5,2.5));
  }

  // The four evaluations of each chord cancel the arbitrary direction
  // of its normal and its endpoint order.
  function reader(parameters) {
    const mlp=network(parameters,[228,128,64,3]);
    const profile=new Float32Array(228);
    return function offsets(ct,p,u,v) {
      const n=cross(u,v);
      let sum=0,sum2=0,t=0;
      for(let x=-8;x<=14;x+=2) {
        const center=move(p,u,x);
        for(let z=-9;z<=9;z++) {
          const start=move(center,n,z);
          let value=0;
          for(let shift=-4;shift<=4;shift+=2)
            value+=ct.at(start[0]+shift*v[0],start[1]+shift*v[1],start[2]+shift*v[2]);
          value*=.2;
          profile[t++]=value; sum+=value; sum2+=value*value;
        }
      }
      const mean=sum/228, scale=1/Math.sqrt(Math.max(16,sum2/228-mean*mean));
      const forward=mlp(profile,mean,scale,false), back=mlp(profile,mean,scale,true);
      return [.5*(forward[0]-back[0]),.5*(forward[2]-back[2])];
    };
  }

  function normal(mesh,d) {
    return mesh.map((p,i)=>{
      const x=i%d, y=Math.floor(i/d);
      const u=sub(mesh[x+1<d?i+1:i],mesh[x?i-1:i]);
      const v=sub(mesh[y+1<d?i+d:i],mesh[y?i-d:i]);
      return unit(cross(u,v));
    });
  }

  function extend(mesh,d) {
    const size=d+2;
    const output=Array.from({length:size*size},(_,i)=>{
      const x=clamp(i%size-1,0,d-1), y=clamp(Math.floor(i/size)-1,0,d-1);
      return mesh[y*d+x];
    });
    function edge(start,stride,inward) {
      const tangent=Array.from({length:size},(_,j)=>{
        const i=start+j*stride+inward;
        return sub(output[i],output[i+inward]);
      });
      for(let j=0;j<size;j++) {
        const index=start+j*stride;
        let u=[0,0,0];
        for(let dx=-3;dx<=3;dx++)
          u=move(u,tangent[clamp(j+dx,0,size-1)],Math.exp(-.5*(dx/.7)**2));
        output[index]=move(output[index+inward],unit(u),8);
      }
    }
    edge(0,1,size); edge((size-1)*size,1,-size);
    edge(0,size,1); edge(size-1,size,-1);
    return output;
  }

  function edges(d) {
    const list=[];
    for(let i=0;i<d*d;i++) {
      if(i%d!==d-1) list.push([i,i+1]);
      if(i+d<d*d) list.push([i,i+d]);
    }
    return list;
  }

  // Conjugate gradients on a screened graph Laplacian. Constrain the seed
  // by keeping its residual and displacement exactly zero.
  function solve(pairs,count,rhs,screen) {
    const n=count.length, mid=n>>1;
    const x=new Float64Array(n), r=rhs.slice();
    r[mid]=0;
    const p=r.slice(), Ap=new Float64Array(n);
    function dot(a,b) {
      let v=0;
      for(let i=0;i<n;i++) v+=a[i]*b[i];
      return v;
    }
    let norm=dot(r,r);
    for(let round=0;round<n && norm>1e-12;round++) {
      for(let i=0;i<n;i++) Ap[i]=(1+screen)*count[i]*p[i];
      for(const [a,b] of pairs) { Ap[a]-=p[b]; Ap[b]-=p[a]; }
      Ap[mid]=0;
      const alpha=norm/dot(p,Ap);
      for(let i=0;i<n;i++) { x[i]+=alpha*p[i]; r[i]-=alpha*Ap[i]; }
      const next=dot(r,r);
      for(let i=0;i<n;i++) p[i]=r[i]+(next/norm)*p[i];
      norm=next;
    }
    return x;
  }

  function adjust(ct,read,mesh,d,pairs) {
    const normals=normal(mesh,d), count=new Uint8Array(mesh.length);
    const rhs=new Float64Array(mesh.length), screen=.025;
    for(const [i,j] of pairs) {
      const u=unit(sub(mesh[j],mesh[i]));
      const v=unit(cross(move(normals[i],normals[j],1),u));
      const a=read(ct,mesh[i],u,v), b=read(ct,mesh[j],u.map(t=>-t),v.map(t=>-t));
      const lo=.5*(a[0]+b[1]), hi=.5*(a[1]+b[0]);
      const slope=(hi-lo)*1.15;
      rhs[i]+=screen*lo-slope;
      rhs[j]+=screen*hi+slope;
      count[i]++; count[j]++;
    }
    const h=solve(pairs,count,rhs,screen);
    const m=mesh.map((v,i)=>move(v,normals[i],1.05*clamp(h[i],-5,5)));
    // One small step towards the nominal eight-voxel spacing.
    const out=m.slice();
    for(const [i,j] of pairs) {
      const delta=sub(m[j],m[i]), u=unit(delta);
      const push=.20*(8-length(delta));
      out[i]=move(out[i],u,-push); out[j]=move(out[j],u,push);
    }
    out[mesh.length>>1]=mesh[mesh.length>>1];
    return out;
  }

  function resample(mesh,d) {
    // Interpolating cubic with a linear continuation at each border.
    const n=4*(d-1)+1;
    function row(v) {
      const a=[move(v[0],sub(v[0],v[1]),1),...v,move(v[d-1],sub(v[d-1],v[d-2]),1)];
      return Array.from({length:n},(_,j)=>{
        const i=Math.min(d-2,j>>2)+1, t=j/4-i+1;
        const u=sub(a[i+1],a[i-1]), z=sub(a[i+2],a[i]);
        return move(move(move(a[i],sub(a[i+1],a[i]),t*t*(3-2*t)),u,.5*t*(t-1)**2),z,.5*t*t*(t-1));
      });
    }
    const rows=Array.from({length:d},(_,k)=>row(mesh.slice(k*d,k*d+d)));
    const cols=Array.from({length:n},(_,k)=>row(rows.map(v=>v[k])));
    return Array.from({length:n*n},(_,j)=>cols[j%n][Math.floor(j/n)]);
  }

  function trace(ct,seed,parameters,steps=5,correction=null) {
    if(!Number.isInteger(steps)||steps<2||steps>10) throw Error("Choose two to ten rings.");
    if(seed.length!==3||seed.some((t,i)=>!Number.isFinite(t)||t<21||t>ct.shape[i]-22))
      throw Error("Move the seed at least 21 voxels inside the block.");
    const frame=orientation(ct,seed);
    const {u,v,strength}=frame;
    if(correction) seed=snap(ct,seed,frame,correction);
    const read=reader(parameters);
    let mesh=Array.from({length:9},(_,i)=>move(move(seed,u,(i%3-1)*8),v,(Math.floor(i/3)-1)*8));
    for(let ring=1;ring<=steps;ring++) {
      if(ring>1) mesh=extend(mesh,ring*2-1);
      const d=2*ring+1, pairs=edges(d);
      for(let round=0;round<(ring===steps?3:2);round++) mesh=adjust(ct,read,mesh,d,pairs);
    }
    const nodes=resample(mesh,steps*2+1), side=steps*8+1;
    if(nodes.some(p=>p.some(x=>!Number.isFinite(x)))) throw Error("Invalid fitted geometry.");
    return {nodes,side,strength};
  }

  return {volume,trace,normal,orientation,snap};
})();
if(typeof module!=="undefined") module.exports=PointTrace;
