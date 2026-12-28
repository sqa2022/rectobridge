"use strict";
const $ = id => document.getElementById(id);
const scene = $("scene"), ctx = scene.getContext("2d");
const frame = document.createElement("canvas"), g = frame.getContext("2d");
const fmt = x => Number(x).toLocaleString("en-US");
const limit = (x,l,h) => Math.max(l,Math.min(x,h));
let mode, scan, items, record, data, seq=0, camera, point, dragging;
const pending = new Map();
window.addField = (id, parts) => pending.get(id)?.resolve(parts);

async function inflate(text) {
  const bytes = Uint8Array.from(atob(text), c=>c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Response(stream).arrayBuffer();
}
function read(id) {
  if(pending.has(id)) return pending.get(id).job;
  const script = document.createElement("script");
  let resolve;
  const job = new Promise((ok,no)=>{
    resolve=ok;
    script.onerror=()=>no(Error("Missing local resource: "+id));
  }).then(parts=>Promise.all(parts.map(inflate))).finally(()=>{
    pending.delete(id); script.remove();
  });
  pending.set(id,{job,resolve});
  script.src="data/"+id+".js";
  document.head.append(script);
  return job;
}
function options(id,pairs,selected) {
  const list=$(id);
  list.replaceChildren(...pairs.map(([v,t])=>new Option(t,String(v))));
  if(selected!==undefined && pairs.some(([v])=>String(v)===String(selected))) list.value=selected;
}
function changeMode(next) {
  const last=$("scan").value;
  mode=next;
  for(const key of ["turn","strip","field"]) $(key).setAttribute("aria-pressed",String(key===mode));
  const keys=mode==="turn"?Object.keys(catalog.volumes):catalog.scans.map(x=>x.code);
  options("scan",keys.map(k=>[k,k.startsWith("P")?k:"PHerc"+k]),mode==="turn"?"PHerc"+last.replace("PHerc",""):last.replace("PHerc",""));
  $("sheets").hidden=mode!=="turn";
  const displays={
    turn:[["ink","Ink"],["support","Source marks"],["alert","Fold alerts"],["clean","Paper only"],["growth","Extensions"]],
    strip:[["radius","Radius"],["added","Repairs"],["mask","Support"]],
    field:[["ink","Reader V5"],["ct","CT slice"],["mix","CT + score"]]
  };
  options("view",displays[mode]);
  changeScan();
}
function changeScan() {
  scan=$("scan").value;
  const rail=$("rail");rail.replaceChildren();
  if(mode==="turn") {
    items=catalog.pages.filter(p=>p.scroll===scan && p.layer==="a");
    options("page",items.map(p=>[p.turn,"Turn "+p.turn]));
  } else if(mode==="strip") {
    const s=catalog.scans.find(i=>i.code===scan);
    items=Array.from({length:s.n},(_,i)=>({...s,slot:i}));
    options("page",items.map(p=>[p.slot,"Slot "+(p.slot+1)]));
  } else {
    items=catalog.fields.filter(i=>i.code===scan);
    options("page",items.map(i=>[i.index,"Field "+(i.index+1)]));
  }
  if(mode==="strip") {
    const img=new Image();
    img.src="thumb/"+scan+".png";img.className="density";
    img.alt="Click an angular band to open the corresponding slot";
    img.onclick=e=>jump(Math.floor(e.offsetX*items.length/img.clientWidth));
    rail.append(img);
  } else {
    items.forEach((r,i)=>{
      const button=document.createElement("button"), img=new Image(), num=document.createElement("span");
      img.loading="lazy";img.alt="";
      img.src="thumb/"+(r.name || scan+"_field"+r.index)+".jpg";
      num.textContent=mode==="turn"?r.turn:r.index+1;
      button.append(img,num);button.onclick=()=>jump(i);
      rail.append(button);
    });
  }
  jump(mode==="field"?0:Math.floor(items.length/2));
}
function jump(i,layer="a",target=null) {
  if(!items.length) return;
  i=limit(i,0,items.length-1);
  $("page").selectedIndex=i;
  $("prev").disabled=i===0;$("next").disabled=i===items.length-1;
  if(mode==="turn") {
    const list=catalog.pages.filter(p=>p.scroll===scan && p.turn===items[i].turn);
    options("layer",list.map(p=>[p.layer,p.layer==="a"?"Main":"Fold "+p.layer.toUpperCase()]),layer);
    $("layer").disabled=list.length===1;
  }
  if(mode!=="strip") {
    const rail=$("rail");
    for(const b of rail.children)b.classList.remove("current");
    const btn=rail.children[i];btn.classList.add("current");
    rail.scrollLeft=btn.offsetLeft-rail.offsetLeft-rail.clientWidth/2+btn.offsetWidth/2;
  }
  openPage(target).catch(report);
}
function report(e) {
  $("status").textContent="Could not open this item. "+e.message;
  console.error(e);
}
async function openPage(target) {
  const token=++seq, m=mode;
  const entry=items[$("page").selectedIndex];
  const r=m==="turn"?catalog.pages.find(p=>p.scroll===scan&&p.turn===entry.turn&&p.layer===$("layer").value):entry;
  const id=r.name || (m==="field"?scan+"_field"+r.index:scan+"-"+r.slot);
  camera=null;data=null;point=null;
  $("read").replaceChildren();$("neighbours").replaceChildren();
  $("save").disabled=true;$("locate").hidden=true;
  $("status").textContent="Opening local data…";
  $("name").textContent=m==="turn"?r.scroll+" · "+r.turn+(r.layer==="a"?"":r.layer):"PHerc"+scan;
  ctx.clearRect(0,0,scene.width,scene.height);
  const arrays=await read(id);
  const fitPage=m==="turn" && catalog.contact && r.scroll==="PHerc0139" && r.layer==="a";
  const fitted=fitPage?new Float32Array((await read(id+"-fit"))[0]):null;
  const smooth=fitPage&&catalog.smooth?new Float32Array((await read(id+"-smooth"))[0]):null;
  let image;
  if(m==="turn") {
    image=new Image(); image.src="ink/"+id+".jpg";await image.decode();
  }
  if(seq!==token) return;
  record=r;
  data={id,fitted,smooth,xyz:m==="strip"?null:new Float32Array(arrays[0]),radii:m==="strip"?new Uint16Array(arrays[0]):null,
        mask:new Uint8Array(arrays[1]),extra:m==="field"?new Float32Array(arrays[2]):new Uint8Array(arrays[2]||0),image};
  frame.width=r.w*(image?4:1);frame.height=r.h*(image?4:1);
  const old=$("view").querySelector('option[value="shift"]');
  if(fitPage&&!old)$("view").add(new Option("M7 displacement","shift"));
  if(!fitPage && old){old.remove();if(!$("view").value)$("view").selectedIndex=0;}
  describe();paint();fit();
  if(target) {inspect(...target);focusPoint();}
}
function describe() {
  const r=record;
  let title,desc,help;
  if(mode==="turn") {
    title="Registered surface";
    desc=fmt(r.original)+" source nodes · "+fmt(r.growth)+" extensions · "+Number(r.output_cm2).toFixed(2)+" cm²";
    help="VOLUTA ink · RectoBridge Anchored mesh. Select a site to compare the other layers and adjacent turns in 3D. The extension view includes unpainted margins.";
  } else if(mode==="strip") {
    title="Independent reconstruction";
    desc=r.n+" ordered slots · "+r.grid.angles+" rays each · "+r.grid.dz+" voxel Z steps";
    help="M7 only. The top strip shows occupied samples across the scan. A slot indexes an angular revolution. Missing areas stay white. Several disconnected pieces may share a slot.";
  } else {
    title="Native CT profiles";
    desc=fmt(r.profiles)+" complete profiles · median Z "+r.z+" · chart "+r.chart;
    help="Each field samples a separate location on an independent surface. The depth slider moves along its local normal. The Reader V5 prediction uses all 21 planes.";
  }
  $("about").textContent=title;$("caption").textContent=desc;$("help").textContent=help;
}
function paint() {
  if(!data) return;
  const {w,h}=record,n=w*h,view=$("view").value;
  const depth=Number($("depth").value);
  $("plane").value=depth;$("depthLabel").hidden=mode!=="field"||view==="ink";
  if(data.image)g.drawImage(data.image,0,0);
  const tile=document.createElement("canvas");
  tile.width=w;tile.height=h;
  const c=tile.getContext("2d"),im=c.createImageData(w,h),a=im.data;
  let peak=1;
  if(mode==="strip") for(const v of data.radii)peak=Math.max(peak,v);
  for(let i=0;i<n;i++) {
    let grey=255,alpha=255;
    if(mode==="turn") {
      const flags=data.mask[i];
      if(view==="ink") alpha=0;
      if(view==="clean"&&flags===1)alpha=0;
      if(view==="support") {grey=0;alpha=flags===1||!flags?0:125;}
      if(view==="alert") {grey=0;alpha=data.extra[i]?148:0;}
      if(view==="growth") {grey=flags&32?0:flags&16?75:flags?210:255;}
      if(view==="shift"&&flags) {
        const j=3*i,f=data.fitted,q=data.xyz;
        grey=230-80*Math.hypot(f[j]-q[j],f[j+1]-q[j+1],f[j+2]-q[j+2]);
      }
    } else if(mode==="strip") {
      const v=data.radii[i];
      if(v) grey=view==="added"?(data.mask[i]?0:205):view==="mask"?35:225-200*v/peak;
    } else if(data.xyz[3*i+2]>0) {
      const ct=data.mask[(10+depth)*n+i],s=limit(data.extra[i],0,1);
      grey=view==="ink"?255*(1-s):view==="ct"?ct:ct*(1-s);
    }
    const j=i*4;
    a[j]=a[j+1]=a[j+2]=grey;a[j+3]=alpha;
  }
  c.putImageData(im,0,0);g.imageSmoothingEnabled=false;
  // A source node is at (4c,4r), not the centre of a 4x4 JPEG block.
  if(mode==="turn") {
    if(["clean","growth","shift"].includes(view)){g.fillStyle="white";g.fillRect(frame.width-2,0,2,frame.height);g.fillRect(0,frame.height-2,frame.width,2);}
    if(view!=="ink")g.drawImage(tile,-2,-2,w*4,h*4);
  } else g.drawImage(tile,0,0);
  $("key").textContent=({ink:"Dark tones indicate a higher ink score.",ct:"Grayscale shows measured intensity.",mix:"The score darkens the CT image.",
    shift:"Darker sites move farther along their local normal in the M7 fit. The ink image stays registered to the original coordinates.",
    clean:"Only unflagged source paper is shown.",growth:"Pale gray marks the original mesh. Dark gray and black show the two extension passes.",
    support:"Shading marks source warnings, numbering concerns and extrapolated margins.",alert:"Dark overlay marks high local bend or stretch. This ranks areas to inspect.",
    mask:"Black indicates an observed or repaired site.",radius:"Darker points are farther from the scan axis.",added:"Repaired sites in black. Original sites in gray."})[view];
  $("status").textContent=mode==="turn"?"Coordinates snap to the nearest grid node. Select a point for details.":"Select a point for its native coordinates.";
  draw();
}


function draw(){
  if(!camera)return;
  const {scale:s,x,y}=camera;
  ctx.clearRect(0,0,scene.width,scene.height);
  ctx.imageSmoothingEnabled=s<1;
  ctx.drawImage(frame,x,y,frame.width*s,frame.height*s);
  if(point){
    const u=x+(point.x+.5)*s,v=y+(point.y+.5)*s;
    ctx.beginPath();
    ctx.arc(u,v,10,0,Math.PI*2);
    ctx.moveTo(u-17,v);ctx.lineTo(u+17,v);
    ctx.moveTo(u,v-17);ctx.lineTo(u,v+17);
    ctx.strokeStyle="white";ctx.lineWidth=4;ctx.stroke();
    ctx.strokeStyle="black";ctx.lineWidth=1.5;ctx.stroke();
  }
  $("position").textContent=frame.width+" × "+frame.height+"   ·   "+(100*s).toFixed(1)+"%";
}
function fit(){
  if(!data)return;
  scene.width=scene.clientWidth;scene.height=scene.clientHeight;
  const scale=Math.min((scene.width-16)/frame.width,(scene.height-16)/frame.height);
  camera={scale,x:(scene.width-scale*frame.width)/2,y:(scene.height-scale*frame.height)/2};
  draw();
}
function zoom(scale,x=scene.width/2,y=scene.height/2){
  if(!camera)return;
  scale=limit(scale,.012,24);
  camera.x=x-(x-camera.x)*scale/camera.scale;
  camera.y=y-(y-camera.y)*scale/camera.scale;
  camera.scale=scale;draw();
}
function focusPoint(){
  if(!point)return;
  camera.scale=mode==="turn"?2:3;
  camera.x=scene.width/2-camera.scale*point.x;
  camera.y=scene.height/2-camera.scale*point.y;
  draw();
}
function label(f){
  return [[1,"paper"],[2,"hole"],[4,"stretch"],[8,"uncertain turn"],[16,"extension 1"],
    [32,"extension 2"],[64,"numbering concern"],[128,"ungraded"]].filter(([n])=>n&f).map(([,s])=>s).join(", ");
}
function inspect(u,v){
  if(!data)return;
  const {w,h}=record,k=mode==="turn"?4:1;
  const x=Math.round(u/k),y=Math.round(v/k),i=x+y*w;
  const readout=$("read");
  readout.replaceChildren();$("neighbours").replaceChildren();$("locate").hidden=true;
  $("save").disabled=true;point=null;
  if(x<0||y<0||x>=w||y>=h){draw();return;}
  const values={"Column, row":x+", "+y};
  let pos,flag;
  if(mode==="strip"){
    const grid=record.grid;
    const angle=x*Math.PI*2/w,radius=data.radii[i]/8;
    if(radius)pos=[grid.cx+radius*Math.sin(angle),grid.cy+radius*Math.cos(angle),grid.first_z+y*grid.dz];
    values["Global column"]=record.slot*w+x;
    flag=data.mask[i]?"repair "+data.mask[i]:"source panel";
  }else{
    if(data.xyz[3*i+2]>0)pos=Array.from(data.xyz.subarray(3*i,3*i+3));
    if(mode==="turn"){
      values["Ink pixel"]=4*x+", "+4*y;
      values["Review"]=data.extra[i]?"high bend":"—";flag=label(data.mask[i]);
    }else if(pos){
      values["V5 score"]=data.extra[i].toFixed(4);
      values["CT at depth"]=data.mask[(10+Number($("depth").value))*w*h+i];
      flag="21 planes";
    }
  }
  values["Support"]=pos?flag:"missing";
  if(pos){
    for(const [i,key] of ["X","Y","Z"].entries())values[key]=pos[i].toFixed(2);
    if(data.fitted){
      const fit=Array.from(data.fitted.subarray(3*i,3*i+3));
      values["M7 fit"]=fit.map(v=>v.toFixed(2)).join(", ");
      values["Shift"]=Math.hypot(...fit.map((v,j)=>v-pos[j])).toFixed(3)+" vox";
      if(data.smooth)values["Regularized"]=Array.from(data.smooth.subarray(3*i,3*i+3),v=>v.toFixed(2)).join(", ");
    }
    $("save").disabled=false;$("locate").hidden=mode!=="turn";
  }
  point={id:data.id,x:x*k,y:y*k,position:pos,contact:pos&&data.fitted?Array.from(data.fitted.subarray(3*i,3*i+3)):null,values};
  if(data.smooth&&pos)point.smooth=Array.from(data.smooth.subarray(3*i,3*i+3));
  for(const [key,val] of Object.entries(values)){
    const a=document.createElement("dt"),b=document.createElement("dd");
    a.textContent=key;b.textContent=val;readout.append(a,b);
  }
  draw();
}
async function neighbours(){
  if(!point?.position||mode!=="turn")return;
  const here=point,target=$("neighbours");
  const list=catalog.pages.filter(p=>p.scroll===scan&&Math.abs(p.turn-record.turn)<=1&&p.name!==here.id);
  const best=[];
  const pitch=catalog.volumes[scan][2],um=catalog.volumes[scan][1];
  target.textContent="Searching neighbouring grids…";
  const [x,y,z]=here.position;
  for(const entry of list){
    const raw=await read(entry.name);
    if(here!==point)return;
    const p=new Float32Array(raw[0]);
    let distance=Infinity,idx=-1;
    for(let j=0;j<p.length;j+=3){
      if(p[j+2]<=0)continue;
      const d=(p[j]-x)**2+(p[j+1]-y)**2+(p[j+2]-z)**2;
      if(d<distance){distance=d;idx=j/3;}
    }
    if(idx>=0 && distance<=(4*pitch)**2)best.push({entry,idx,distance:Math.sqrt(distance)});
  }
  if(here!==point)return;
  target.textContent=best.length?"Closest nodes within four grid steps":"No adjacent node within four grid steps.";
  for(const {entry:e,idx,distance} of best.sort((a,b)=>a.distance-b.distance)){
    const b=document.createElement("button");
    b.textContent=e.turn+e.layer+" · "+(distance*um).toFixed(0)+" µm";
    b.onclick=()=>jump(items.findIndex(p=>p.turn===e.turn),e.layer,[4*(idx%e.w),4*Math.floor(idx/e.w)]);
    target.append(b);
  }
}
function exportPoint(){
  if(!point?.position)return;
  const link=document.createElement("a");
  link.download=point.id+"-point.json";
  const blob=new Blob([JSON.stringify({scan,workspace:mode,...point},null,2)],{type:"application/json"});
  link.href=URL.createObjectURL(blob);link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),500);
}
for(const key of ["turn","strip","field"])$(key).onclick=()=>changeMode(key);
$("prev").onclick=()=>jump($("page").selectedIndex-1);
$("next").onclick=()=>jump($("page").selectedIndex+1);
$("scan").onchange=changeScan;
$("page").onchange=()=>jump($("page").selectedIndex);
$("layer").onchange=()=>openPage().catch(report);
$("view").onchange=paint;
$("depth").oninput=()=>{paint();if(point)inspect(point.x,point.y);};
$("fit").onclick=fit;$("one").onclick=()=>zoom(1);
$("in").onclick=()=>zoom((camera?.scale||1)*1.6);
$("out").onclick=()=>zoom((camera?.scale||1)/1.6);
$("locate").onclick=()=>neighbours().catch(report);$("save").onclick=exportPoint;
scene.onwheel=e=>{e.preventDefault();if(camera)zoom(camera.scale*Math.exp(-e.deltaY*.0015),e.offsetX,e.offsetY);};
scene.onpointerdown=e=>{
  if(!camera)return;
  scene.setPointerCapture(e.pointerId);
  dragging={x:e.offsetX,y:e.offsetY,a:camera.x,b:camera.y};
};
scene.onpointermove=e=>{
  if(!dragging||!camera)return;
  camera.x=dragging.a+e.offsetX-dragging.x;camera.y=dragging.b+e.offsetY-dragging.y;
  draw();
};
scene.onpointerup=e=>{
  if(dragging&&camera&&Math.hypot(e.offsetX-dragging.x,e.offsetY-dragging.y)<4)
    inspect(Math.floor((e.offsetX-camera.x)/camera.scale),Math.floor((e.offsetY-camera.y)/camera.scale));
  dragging=null;
};
scene.onpointercancel=()=>{dragging=null;};
scene.ondblclick=focusPoint;
window.addEventListener("resize",fit);
window.addEventListener("keydown",e=>{
  if(["SELECT","INPUT"].includes(e.target.tagName))return;
  if(e.key==="ArrowRight")$("next").click();
  if(e.key==="ArrowLeft")$("prev").click();
});
changeMode("turn");
