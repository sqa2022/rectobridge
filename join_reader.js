"use strict";
const $ = id => document.getElementById(id);
const all = window.ctReview;
const angle = x => x === null ? "—" : x.toFixed(1) + "°";
const wideId = s => Object.keys(s.wide)[0];
const warned = (r,s) => r[1] !== null && r[1] >= s.cut;
const text = (id, value) => { $(id).textContent = value; };
const image = src => {
  const im = new Image();
  im.src = src;
  return im.decode().then(() => im);
};
let list, pos, s, pair, current, images, revision = 0;
for (const scan of new Set(all.map(x => x.scan))) $("scan").add(new Option(scan,scan));
text("summary", all.length+" seams · "+all.reduce((n,x)=>n+x.rows.length,0).toLocaleString("en")+" bridges");

function filter() {
  const key = $("filter").value;
  list = all.filter(x => (!$("scan").value || $("scan").value === x.scan) &&
    (key === "all" || key === "large" && x.large ||
    key === "pair" && wideId(x) || key === "flag" && x.rows.some(r=>warned(r,x)) ||
    key === "missing" && x.rows.some(r=>r[1]===null)));
  $("seam").replaceChildren(...list.map((x,i)=>new Option(x.left+" → "+x.right.split("_")[1],i)));
  for (const id of ["prev","next","seam"]) $(id).disabled = !list.length;
  $("results").hidden = !list.length;
  text("empty",list.length?"":"No seam matches. Select another scan or filter.");
  if (list.length) move(key === "all" ? Math.max(0,list.findIndex(x=>x.large && wideId(x))) : 0);
  else {
    text("pos","0 results");
    revision++;
  }
}

function move(i) {
  pos=(i+list.length)%list.length;
  s=list[pos];
  $("seam").value=pos;
  text("pos",(pos+1)+" / "+list.length);
  $("paired").disabled = !wideId(s);
  show($("filter").value==="pair");
}

async function show(compare) {
  const token = ++revision;
  pair = compare;
  const id = pair ? Number(wideId(s)) : s.centre;
  const prefix=(pair?"wide/":"s/")+s.scan+"-"+id+"-";
  const files=[prefix+(pair?"join":"depth")+".png",prefix+"cuts.png","profiles/"+s.left+".png"];
  files.push(pair ? prefix+"near.png" : prefix+"row.png");
  $("regular").setAttribute("aria-pressed",!pair);
  $("paired").setAttribute("aria-pressed",pair);
  $("traceBlock").hidden=pair;
  $("view").classList.toggle("pair",pair);
  $("nearFig").hidden=!pair;
  text("loading","Loading local CT…");
  text("heading",s.left+" → "+s.right+" · face "+(1+s.rows.findIndex(x=>x[0]===id)));
  text("cap",pair?"Join · 33 × 33 cells":"Joined surface · 25 depths");
  text("length",s.lengths[1].toFixed(2)+" mm with surface signal / "+s.lengths[0].toFixed(2)+" mm of mesh");
  text("flagCount",s.rows.filter(r=>warned(r,s)).length+" warnings · threshold "+angle(s.cut));
  images=null;
  try {
    const result=await Promise.all(files.map(image));
    if (token!==revision) return;
    images=result;
  } catch(e) {
    if(token===revision) text("loading","One or more local images could not load. Check the data folders.");
    return;
  }
  text("loading","");
  const chosen=s.rows.findIndex(x=>x[0]===id);
  $("faceList").replaceChildren(...s.rows.map((r,j)=>{
    const b=document.createElement("button");
    b.textContent=(j+1)+(r[1]===null?"?":"");
    b.title=angle(r[1]);
    b.classList.toggle("alert",warned(r,s));
    b.onclick=()=>profile(j);
    return b;
  }));
  profile(chosen);
  draw();
}

function paint(id,img,k,count,mult=1) {
  const c=$(id), w=img.width,h=img.height/count;
  c.width=w*mult;
  c.height=h*mult;
  const g=c.getContext("2d");
  g.imageSmoothingEnabled=false;
  g.drawImage(img,0,h*k,w,h,0,0,c.width,c.height);
  return g;
}

function line(g,a,b,dash=false) {
  g.save();
  if (dash) g.setLineDash([6,6]);
  g.beginPath();
  g.moveTo(...a);
  g.lineTo(...b);
  g.strokeStyle="black";
  g.lineWidth=4;
  g.stroke();
  g.strokeStyle="white";
  g.lineWidth=2;
  g.stroke();
  g.restore();
}

function profile(j) {
  if(!images) return;
  current=j;
  const r=s.rows[j],g=paint("profile",images[2],j,s.rows.length,5);
  for(const x of [120,240]) line(g,[x,0],[x,65],true);
  for(const [i,button] of Array.from($("faceList").children).entries())
    button.setAttribute("aria-pressed",i===j);
  text("angles","Face "+(j+1)+" · Join "+angle(r[1])+" · Closest "+angle(r[2])+
       (warned(r,s)?" · Review":r[1]===null?" · Missing CT support":""));
  text("location","Row / column  "+r[3].slice(0,2).join(", ")+" → "+r[3].slice(2).join(", ")+
       "  ·  XYZ  "+r[5].join(", "));
}

function draw() {
  if(!images) return;
  const d=Number($("depth").value), overlay=$("overlay").checked;
  text("position",d+" vox · "+Math.round(d*s.um)+" µm");
  const panels=[paint("surface",images[0],d+12,25)];
  if (pair) panels.push(paint("near",images[3],d+12,25));
  else {
    const g=paint("trace",images[3],0,1);
    if(overlay) for(const x of [512,528]) line(g,[x,0],[x,73],true);
  }
  const xy=paint("xy",images[1],0,2,4);
  const cut=paint("oblique",images[1],1,2,4);
  const [a,b,c]=pair? s.wide[wideId(s)] : s.outline;
  const lift=p=>p.slice(0,2).map(z=>(z+.5)*4);
  const w=Math.hypot(...a.map((v,i)=>b[i]-v));
  if(overlay) {
    for(const g of panels) {
      const x=g.canvas.width/2, y=g.canvas.height/2;
      for (const z of [x-8,x+8]) {
        line(g,[z,y-13],[z,y-7]);
        line(g,[z,y+7],[z,y+13]);
      }
    }
    if(pair) line(xy,lift(a),lift(c),true);
    line(xy,lift(a),lift(b));
    line(cut,[194-2*w,194],[194+2*w,194]);
    for (const g of [xy,cut]) line(g,[22,361],[22+2000/s.um,361]);
  }
  text("description",pair?
    "Same departure, two right cells. Solid line for Join, dashed for closest. Both projected into one XY slice. Scale bar 0.5 mm.":
        "The markers bracket the selected bridge. XY shows the projection. The right section contains the crossing. Scale bars 0.5 mm. Black gaps have no samples.");
}
$("risk").onclick=()=>profile(s.rows.reduce((best,r,j)=> (r[1]??-1)>(s.rows[best][1]??-1)?j:best,0));
$("export").onclick=()=>{
  if(!images) return;
  const [id,theta,nearest,address,closest,xyz]=s.rows[current];
  const item={left:s.left,right:s.right,face:current+1,id,theta,nearest,address,closest,xyz,threshold:s.cut};
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(item,null,2)],{type:"application/json"}));
  a.download=s.left+"-face-"+(current+1)+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$("depth").oninput=draw;
$("overlay").onchange=draw;
$("zero").onclick=()=>{$("depth").value=0;draw();};
$("prev").onclick=()=>move(pos-1);
$("next").onclick=()=>move(pos+1);
$("seam").onchange=()=>move(Number($("seam").value));
$("scan").onchange=$("filter").onchange=filter;
$("regular").onclick=()=>show(false);
$("paired").onclick=()=>show(true);
document.addEventListener("keydown",e=>{
  if(e.key==="["||e.key==="]") {
    $("depth").value=Number($("depth").value)+(e.key==="]"?1:-1);
    draw();
  }
});
filter();
