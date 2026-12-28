"use strict";

const $ = id => document.getElementById(id);
const strips = rolls.strips;
let strip, seam, images, ticket = 0;

function options(select, values) {
  select.replaceChildren(...values.map((label, i) => new Option(label, i)));
}

function crop(canvas, image, name, row, col, sign) {
  const {width:w, height:h} = canvas;
  const g = canvas.getContext("2d");
  const scale = +$("zoom").value;
  const x = Math.round(w*(sign > 0 ? .80 : .20)), y = h/2;
  g.fillStyle = "#f5f5f5";
  g.fillRect(0,0,w,h);
  if (image) {
    g.imageSmoothingEnabled = scale < 4;
    g.drawImage(image, x-4*col*scale, y-4*(row+.5)*scale, image.width*scale, image.height*scale);
  }
  for (const [color,width] of [["white",7],["black",3]]) {
    g.strokeStyle = color;
    g.lineWidth = width;
    g.beginPath();
    g.arc(x,y,19,0,Math.PI*2);
    g.moveTo(x+24*sign,y);
    g.lineTo(x+90*sign,y);
    g.stroke();
  }
  $(sign>0 ? "sourceL" : "sourceR").textContent =
    name+" · rows "+row+"–"+(row+1)+" · column "+col;
}

const diff = (a,b) => a.map((x,i) => x-b[i]);
const unit = a => a.map(x => x/Math.hypot(...a));
const dot = (a,b) => a.reduce((t,v,k) => t+v*b[k],0);
const cross = (a,b) => a.map((_,i) => a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3]);

function geometry(points) {
  const canvas = $("mesh"), g = canvas.getContext("2d");
  const u = unit(diff(points[1],points[0]));
  const n = unit(cross(u,diff(points[4],points[0]))), v=cross(n,u);
  const tilt = +$("tilt").value*Math.PI/180;
  const center = points[0].map((_,i) => points.reduce((t,p) => t+p[i]/8,0));
  const xy = points.map(p => {
    const q=diff(p,center);
    return [dot(u,q),dot(v,q)*Math.cos(tilt)+dot(n,q)*Math.sin(tilt)];
  });
  const s = Math.min(...xy.flatMap(([x,y]) => [405/Math.abs(x),112/Math.abs(y)]));
  const uv = xy.map(([x,y]) => [450+x*s,143+y*s]);
  g.clearRect(0,0,900,286);
  for (let i=0;i<3;i++) {
    g.beginPath();
    for (const k of [i,i+1,i+5,i+4]) g.lineTo(...uv[k]);
    g.closePath();
    g.fillStyle = i===1 ? "#c3c3c3" : "#fff";
    g.fill();
    g.strokeStyle="#141414";
    g.lineWidth=3;
    g.stroke();
  }
  g.fillStyle="#111";
  for (const p of uv) {
    g.beginPath();
    g.arc(...p,6,0,Math.PI*2);
    g.fill();
  }
}

function timeline(index) {
  const m=$("marks"), g=m.getContext("2d"), w=m.width;
  g.clearRect(0,0,w,55);
  const r=seam.rc, offset=r[0][0], span=r.at(-1)[0]-offset;
  g.fillStyle="#ddd";g.fillRect(5,26,w-10,2);
  r.forEach(([y],k) => {
    g.fillStyle=k===index ? "#000" : "#777";
    const x=7+(w-14)*(y-offset)/span;
    if(k===index) g.fillRect(x-6,0,12,55);
    else g.fillRect(x-1,17,3,20);
  });
}

function draw() {
  const k=+$("pos").value;
  const [r,x,t,y]=seam.rc[k], p=seam.xyz[k], test=seam.probe?.[k];
  crop($("left"),images?.[0],seam.left,r,x,1);
  crop($("right"),images?.[1],seam.right,t,y,-1);
  timeline(k);
  geometry(p);
  const lengths=[1,5].map(i => (Math.hypot(...diff(p[i+1],p[i]))*strip.um/1000).toFixed(3));
  $("number").textContent="Bridge "+(k+1)+" / "+seam.rc.length+" · "+seam.left+" → "+seam.right.split("_")[1];
  $("metric").textContent="Crossing lengths "+lengths.join(" and ")+" mm";
  const center=p[0].map((_,i) => [1,2,5,6].reduce((v,j)=>v+p[j][i]/4,0).toFixed(2));
  $("address").textContent="Scan "+strip.scan+" · XYZ "+center.join(", ");
  const m7=test?.[0];
  $("evidence").textContent=test ?
    "M7 at centre · "+(m7<0 ? "outside sampled blocks" : m7 ? "paper" : "miss")+
    ".  t2 within three voxels · "+(test[4]?"centre and all corners on the same chart":test[3]?"centre only checked here":"no centre hit")+
    ".":"Only geometry and the source marks were checked here.";
  $("prevFace").disabled=k===0;
  $("nextFace").disabled=k===seam.rc.length-1;
}

async function chooseSeam(j,k=0) {
  const id=++ticket;
  seam=strip.edges[j]; images=null;
  $("seam").value=j;
  $("pos").max=seam.rc.length-1;
  $("pos").value=k;
  $("back").disabled=j===0;
  $("next").disabled=j===strip.edges.length-1;
  $("weak").disabled=!strip.edges.some(s=>s.probe?.some(row=>row[0]===0));
  $("status").textContent="Loading local ink…";
  draw();
  try {
    const pair=await Promise.all([seam.left,seam.right].map(async name=>{
      const img=new Image();
      img.src=rolls.ink+name+".jpg";
      await img.decode();
      return img;
    }));
    if(id!==ticket) return;
    images=pair; draw();
    $("status").textContent=strip.name+" · "+(strip.edges.length+1)+" maps";
  } catch {
    if (id===ticket) $("status").textContent="Ink is unavailable. Check the local ink folder.";
  }
}

function chooseStrip(i) {
  strip=strips[i];
  options($("seam"),strip.edges.map(s => s.left.split("_")[1]+" → "+s.right.split("_")[1]));
  chooseSeam(0);
}

$("weak").onclick=()=>{
  const start=+$("seam").value;
  for(let i=0;i<=strip.edges.length;i++){
    const j=(start+i)%strip.edges.length;
    const k=strip.edges[j].probe.findIndex((r,h)=>r[0]===0 && (i>0 || h>+$("pos").value));
    if(k>=0) return chooseSeam(j,k);
  }
};
$("save").onclick=()=>{
  const k=+$("pos").value;
  const record={scan:strip.scan,voxel_um:strip.um,left:seam.left,right:seam.right,
    top_row_col_each_side:seam.rc[k],bridge_xyz:[1,2,6,5].map(i=>seam.xyz[k][i]),
    evidence:seam.probe?.[k],probe_order:["M7","M7 -12","M7 +12","t2 centre","t2 common chart"],
    source:"VOLUTA by AndreasHad04. RectoBridge Join, CC BY-NC 4.0."};
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:"application/json"}));
  a.download=seam.left+"-"+seam.right+"-"+k+".json";
  a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$("marks").onclick=e=>{
  const r=$("marks").getBoundingClientRect(),rows=seam.rc;
  const y=rows[0][0]+(e.clientX-r.left)/r.width*(rows.at(-1)[0]-rows[0][0]);
  $("pos").value=rows.reduce((i,a,j)=>Math.abs(a[0]-y)<Math.abs(rows[i][0]-y)?j:i,0);
  draw();
};
$("strip").onchange=e=>chooseStrip(+e.target.value);
$("seam").onchange=e=>chooseSeam(+e.target.value);
$("back").onclick=()=>chooseSeam(+$("seam").value-1);
$("next").onclick=()=>chooseSeam(+$("seam").value+1);
$("prevFace").onclick=()=>{$("pos").stepDown();draw()};
$("nextFace").onclick=()=>{$("pos").stepUp();draw()};
for(const control of ["pos","zoom","tilt"]) $(control).oninput=draw;
options($("strip"),strips.map(r=>r.name));
const seams=strips.flatMap(r=>r.edges);
$("totals").textContent=strips.length+" strips · "+seams.length+" seams · "+
  seams.reduce((s,r)=>s+r.rc.length,0).toLocaleString()+" bridges";
chooseStrip(0);
