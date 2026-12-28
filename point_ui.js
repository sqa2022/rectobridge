/* Local CT inspection. Axis order in the user interface and meshes is XYZ. */
const byId=id=>document.getElementById(id);
const axes=["x","y","z"];
const views=[["xy",0,1,2],["xz",0,2,1],["yz",1,2,0]];
const limit=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const decoded=text=>Uint8Array.from(atob(text),c=>c.charCodeAt(0));
const model=new Float32Array(decoded(edge).buffer), snapModel=new Float32Array(decoded(snapWeights).buffer);
let volume=null, example=null, seed=null, cursor=null, mesh=null;
let compareMode='fit', saved={};
let origin=[0,0,0], historyStack=[], lastMs=0;
const contains=q=>q.every((t,k)=>t>=0 && t<=volume.shape[k]-1);
const world=q=>q.map((t,i)=>origin[i]+t);
const format=q=>q.map(x=>x.toFixed(1)).join(", ");

function setNotice(text,warning=false) {
  const label=byId("status");
  label.setAttribute("role",warning?"alert":"status");
  label.textContent=text;
}

function geometry(xAxis,yAxis) {
  const w=volume.shape[xAxis],h=volume.shape[yAxis],scale=592/Math.max(w,h);
  return {w,h,scale,x:(592-w*scale)/2,y:(592-h*scale)/2};
}

function grey(ctx,w,h,intensity,box) {
  const layer=document.createElement("canvas");
  layer.width=w; layer.height=h;
  const c=layer.getContext("2d"), image=c.createImageData(w,h);
  for(let y=0,k=0;y<h;y++) for(let x=0;x<w;x++,k+=4) {
    const v=(intensity(x,y)-10)*1.55;
    image.data[k]=image.data[k+1]=image.data[k+2]=v; image.data[k+3]=255;
  }
  c.putImageData(image,0,0);
  ctx.fillStyle="#111";ctx.fillRect(0,0,592,592);
  ctx.drawImage(layer,box.x,box.y,w*box.scale,h*box.scale);
}

function outline(ctx) {
  ctx.strokeStyle="#000"; ctx.lineWidth=6; ctx.stroke();
  ctx.strokeStyle="#fff"; ctx.lineWidth=2.8; ctx.stroke();
}

function marker(ctx,x,y) {
  ctx.beginPath();
  for(const sign of [-1,1]){
    ctx.moveTo(x+7*sign,y);ctx.lineTo(x+23*sign,y);
    ctx.moveTo(x,y+7*sign);ctx.lineTo(x,y+23*sign);
  }
  outline(ctx);
}

function snapshot(text) {
  const v=new Float32Array(decoded(text).buffer);
  const nodes=Array.from({length:41*41},(_,i)=>Array.from(v.subarray(3*i,3*i+3)));
  return {nodes,side:41,normals:PointTrace.normal(nodes,41)};
}

function active() {
  return compareMode==="fit"?mesh:saved[compareMode];
}

function cut(ctx,box,u,v,w) {
  const depth=cursor[w];
  const x=p=>box.x+(p[u]+.5)*box.scale, y=p=>box.y+(p[v]+.5)*box.scale;
  const triangle=(a,b,c)=>{
    let start=false;
    for(const [p,q] of [[a,b],[b,c],[c,a]]) {
      if((p[w]<=depth)===(q[w]<=depth)) continue;
      const t=(depth-p[w])/(q[w]-p[w]);
      const X=x(p)+(x(q)-x(p))*t,Y=y(p)+(y(q)-y(p))*t;
      if(start)ctx.lineTo(X,Y);
      else ctx.moveTo(X,Y);
      start=true;
    }
  };
  if(byId("show").checked && mesh) {
    ctx.beginPath();
    const {nodes,side}=active();
    for(let j=0;j<side-1;j++) for(let i=0;i<side-1;i++) {
      const k=i+side*j;
      triangle(nodes[k],nodes[k+1],nodes[k+side+1]);
      triangle(nodes[k],nodes[k+side],nodes[k+side+1]);
    }
    outline(ctx);
  }
  marker(ctx,x(cursor),y(cursor));
}

function onSurface(i,j,depth) {
  const {nodes,side,normals}=active(), x=limit(i|0,0,side-2), y=limit(j|0,0,side-2), t=i-x,s=j-y;
  const p=[0,0,0];
  for(let b=0;b<2;b++) for(let a=0;a<2;a++){
    const k=x+a+(y+b)*side, w=(a?t:1-t)*(b?s:1-s);
    for(let c=0;c<3;c++) p[c]+=w*(nodes[k][c]+depth*normals[k][c]);
  }
  return p;
}

function texture() {
  const ctx=byId("paper").getContext("2d");
  if(!mesh){ctx.clearRect(0,0,592,592);return}
  const depth=Number(byId("depth").value);
  byId("dv").textContent="Offset "+depth;
  const n=2*(active().side-1)+1;
  grey(ctx,n,n,(i,j)=>{
    const p=onSurface(i/2,j/2,depth);
    return contains(p)?volume.at(...p):0;
  },{x:0,y:0,scale:592/n});
}

function render() {
  if(!volume) return;
  for(const [id,u,v,w] of views) {
    const ctx=byId(id).getContext("2d"), box=geometry(u,v), point=cursor.slice();
    grey(ctx,box.w,box.h,(i,j)=>{
      point[u]=i;point[v]=j;return volume.at(...point);
    },box);
    cut(ctx,box,u,v,w);
    const slider=byId(axes[w]);
    slider.max=volume.shape[w]-1;slider.min=0;slider.value=Math.round(cursor[w]);
    byId(axes[w]+"v").textContent=axes[w].toUpperCase()+" "+world(cursor)[w].toFixed(1);
  }
  texture();
  byId("xyz").textContent="Crosshair XYZ  "+format(world(cursor));
  byId("undo").disabled=historyStack.length===0;
  byId("timing").textContent=mesh?mesh.nodes.length.toLocaleString("en-US")+" vertices  ·  "+lastMs+" ms":"";
  byId("download").disabled=!mesh || compareMode!=="fit" || !mesh.nodes.every(contains);
  byId("compare").hidden=!example.scores||!mesh||mesh.snap||mesh.side!==41||!seed.every((v,i)=>v===example.seed[i]);
  for(const id of ["fit","old","reference"]) byId(id).setAttribute("aria-pressed",String(compareMode===id));
  if(compareMode!=="fit")byId("timing").textContent=compareMode==="old"?"Previous fit  ·  read only":"ATLAS reference  ·  read only";
}

function run(point,save=false) {
  if(!volume) return;
  try {
    const start=performance.now();
    const result=PointTrace.trace(volume,point,model,Number(byId("size").value),byId("snap").checked?snapModel:null);
    lastMs=Math.round(performance.now()-start);
    if(save && mesh) {
      historyStack.push({seed,size:mesh.side,snap:mesh.snap});
      if(historyStack.length>24) historyStack.shift();
    }
    seed=point.slice();mesh=result;mesh.snap=byId("snap").checked;
    mesh.normals=PointTrace.normal(mesh.nodes,mesh.side);
    compareMode="fit";
    cursor=mesh.nodes[mesh.nodes.length>>1].slice();
    const change=Math.sqrt(cursor.reduce((r,x,k)=>r+(x-seed[k])**2,0));
    let note=mesh.snap?"Adjusted by "+change.toFixed(2)+" voxels. ":"Seed locked. ";
    note+="Click the surface to locate a fibre in all three cuts.";
    if(mesh.strength<.5)note+=" Weak local direction. Check the trace near the seed.";
    if(!mesh.nodes.every(contains))note="Surface extends beyond this block. Pick a smaller size or move the seed.";
    setNotice(note);
  } catch(err) {
    setNotice(err.message,true);
    if(!mesh)cursor=point.slice();
    else {byId("snap").checked=mesh.snap;byId("size").value=(mesh.side-1)/8;}
  }
  render();
}

function place(item,bytes) {
  const next=PointTrace.volume(bytes,item.shape);
  volume=next;example=item;origin=item.origin.slice();historyStack=[];mesh=null;
  axes.forEach((a,i)=>{byId("o"+a).value=origin[i]});
  saved=item.scores?{old:snapshot(item.old),reference:snapshot(item.reference)}:{};
  compareMode="fit";
  byId("scores").textContent=item.scores?"Within 2 voxels   ·   Previous "+(100*item.scores[0]).toFixed(1)+"%   ·   Current "+(100*item.scores[1]).toFixed(1)+"%":"";
  seed=item.seed.slice();cursor=seed.slice();
  byId("source").textContent=item.source;
  byId("depth").value=0;byId("snap").checked=false;byId("size").value=5;
  run(seed);
}

function currentOrigin() {
  const values=axes.map(a=>byId("o"+a).valueAsNumber);
  if(!values.every(v=>Number.isSafeInteger(v)&&v>=0&&v<10000000)) throw Error("Use nonnegative integer coordinates below ten million.");
  return values;
}

function click(e) {
  const box=e.target.getBoundingClientRect();
  return [(e.clientX-box.left)/box.width,(e.clientY-box.top)/box.height];
}
for(const [id,u,v,w]of views) {
  byId(id).onclick=e=>{
    if(!volume) return;
    const b=geometry(u,v), [x,y]=click(e), p=cursor.slice();
    p[u]=(592*x-b.x)/b.scale-.5;p[v]=(592*y-b.y)/b.scale-.5;
    run(p,true);
  };
  byId(axes[w]).oninput=e=>{if(volume){cursor[w]=+e.target.value;render()}};
}
byId("paper").onclick=e=>{
  if(!mesh)return;
  const [x,y]=click(e), n=active().side-1;
  const p=onSurface(limit(x*n,0,n),limit(y*n,0,n),Number(byId("depth").value));
  if(contains(p)){cursor=p;render()}
};
for(const id of ["fit","old","reference"]) byId(id).onclick=()=>{
  compareMode=id;
  byId("show").checked=true;
  setNotice(id==="fit"?"Seed locked. Click the surface to locate a fibre in all three cuts.":"Inspecting a saved surface. Choose Current fit to export. Click in a cut to start another trace.");
  render();
};
byId("depth").oninput=texture;
byId("show").onchange=render;
for(const id of ["size","snap"])byId(id).onchange=()=>run(seed,true);
byId("centre").onclick=()=>{if(mesh){cursor=mesh.nodes[mesh.nodes.length>>1].slice();render()}};
byId("undo").onclick=()=>{
  const state=historyStack.pop();
  if(!state)return;
  byId("size").value=(state.size-1)/8; byId("snap").checked=state.snap;
  run(state.seed);
};
byId("reset").onclick=()=>{
  if(!example)return;
  byId("depth").value=0; byId("show").checked=true;byId("size").value=5;byId("snap").checked=false;
  run(example.seed,true);
};
for(const a of axes)byId("o"+a).onchange=()=>{
  try{origin=currentOrigin();render()}catch(err){setNotice(err.message,true)}
};
byId("download").onclick=()=>{
  if(!mesh||compareMode!=="fit"||!mesh.nodes.every(contains))return;
  try{
    origin=currentOrigin();
    if(mesh.nodes.some(p=>world(p)[2]<=0))throw Error("Z=0 is reserved for missing data. Check the origin or shrink the patch.");
    const id="RB-"+world(seed).map(Math.round).join("-");
    const spec={w:mesh.side,h:mesh.side,id};
    const info={source:example.source,origin,seed:world(seed),fitted:world(mesh.nodes[mesh.nodes.length>>1]),adjusted:mesh.snap};
    const xyz=Float32Array.from(mesh.nodes.flatMap(world));
    const blob=segmentFile(spec,xyz,[],new Set(),info);
    const a=document.createElement("a");
    a.download=id+".zip";a.href=URL.createObjectURL(blob);a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  }catch(err){setNotice(err.message,true)}
};

// Parse only a bounded, primitive C-order uint8 array. Never execute a header.
function readBlock(buffer) {
  const data=new Uint8Array(buffer), header=new DataView(buffer);
  if(data.length<12 || ![147,78,85,77,80,89].every((b,i)=>data[i]===b) ||
     ![1,2,3].includes(data[6]) || data[7]!==0) throw Error("Choose a NumPy .npy file.");
  const start=data[6]===1?10:12;
  const length=start===10?header.getUint16(8,true):header.getUint32(8,true);
  if(length>4096 || length+start>=data.length)throw Error("Invalid NumPy header.");
  const text=new TextDecoder().decode(data.subarray(start,start+length));
  const match=text.match(/['"]shape['"]\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,?\s*\)/);
  if(!match || !/['"]descr['"]\s*:\s*['"][|=<>]?u1['"]/.test(text) ||
     !/['"]fortran_order['"]\s*:\s*False/.test(text))throw Error("Use a C-order uint8 array with three dimensions (Z, Y, X).");
  const shape=match.slice(1).map(Number).reverse();
  if(shape.some(x=>x<65||x>512))throw Error("Use 65 to 512 voxels per dimension.");
  if(shape[0]*shape[1]*shape[2]!==data.length-start-length)throw Error("Unexpected array length.");
  const item={name:"Local array",shape,seed:shape.map(v=>(v-1)/2),origin:[0,0,0],source:"Local uint8 array"};
  return [item,data.subarray(start+length)];
}

const menu=byId("samples");
menu.add(new Option("Local array",""));
menu.options[0].disabled=true;
for(const [k,item]of samples.entries()) menu.add(new Option(item.name,k));
function choose(index) {
  const item=samples[index];
  menu.value=String(index);
  byId("world").open=false;
  place(item,decoded(item.data));
}
menu.onchange=()=>choose(Number(menu.value));
menu.hidden=samples.length===0;
byId("file").onchange=async e=>{
  const input=e.target,file=input.files[0];
  if(!file)return;
  try {
    if(file.size>512**3+4108)throw Error("This array is too large. Crop a smaller block.");
    const [item,data]=readBlock(await file.arrayBuffer());
    menu.value="";
    byId("world").open=true;
    place(item,data);
  }catch(err){setNotice(err.message,true)}
  finally{input.value=""}
};
if(samples.length)choose(0);
else setNotice("Open a local .npy array to begin. See Controls and input format below.");
