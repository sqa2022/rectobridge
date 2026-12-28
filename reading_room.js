"use strict";
const el = id => document.getElementById(id);
const canvas = el("surface");
const ctx = canvas.getContext("2d");
const labels = {
  t: ["Studio ink", "M7 support", "Displacement", "Review flags"],
  f: ["CT fibres", "Reader V5", "Studio ink", "Radial gap"],
  x: ["Raw CT", "t2", "VOLUTA", "Refined", "Strip", "Anchored T", "Anchored R", "Anchored strip"]
};
const traces = ["", "W", "T", "R", "S", "C", "A", "B"];
const pad = v => String(v).padStart(3, "0");
const number = v => Number(v).toLocaleString("en-US");
const pct = (v, n) => n ? (v * 100 / n).toFixed(2) + "%" : "—";
const total = (rs,k) => rs.reduce((s,r) => s + Number(r[k]),0);
const crops = book.crops.slice().sort((a,b)=>a-b).concat(book.long.map(t=>t+1000));
function pageId(k,value) {
  return (k==="f" && value>1000?"l":k)+pad(value%1000);
}
let mode, index, seq, page, bytes, images, dimension, left, right, generation = 0;
let split = false, hidden = false, circle = true, pin = null;
let width, height, zoom, x0, y0, drag;
const selected = (node, active) => node.setAttribute("aria-pressed", String(active));
const show = (id, yes) => el(id).hidden = !yes;
const position = p => [(p[0]-x0)/zoom,(p[1]-y0)/zoom];
const local = e => {
  const rect = canvas.getBoundingClientRect();
  return [e.clientX-rect.left, e.clientY-rect.top];
};
function size() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  canvas.width = Math.round(width*ratio);
  canvas.height = Math.round(height*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0);
  fit();
}
function fit() {
  if (!dimension || !width) return;
  zoom = Math.min(width/dimension[0],height/dimension[1]);
  x0 = (width-dimension[0]*zoom)/2;
  y0 = (height-dimension[1]*zoom)/2;
  draw();
}
function magnify(factor,p=[width/2,height/2]) {
  if (!dimension) return;
  const [x,y] = position(p);
  const start = Math.min(width/dimension[0],height/dimension[1]);
  zoom = Math.max(start*.75, Math.min(start*32,zoom*factor));
  x0=p[0]-zoom*x;
  y0=p[1]-zoom*y;
  draw();
}
function layer(k) {
  const image = images[mode==="x"?0:k];
  const [w,h]=dimension;
  ctx.imageSmoothingEnabled=zoom<4;
  ctx.drawImage(image,0,0,w,h);
  if(mode!=="x") return;
  ctx.translate(.5,.5);
  if(circle) {
    ctx.beginPath();
    ctx.arc(120,120,page.r,0,2*Math.PI);
    ctx.setLineDash([5/zoom,4/zoom]);
    ctx.lineWidth=1/zoom;
    ctx.strokeStyle="white";
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if(!hidden && k) {
    const frame=page.frames[Number(el("z").value)];
    const lines=Object.entries(frame.paths).filter(([name])=>name[0]===traces[k]);
    for(const [i,[,list]] of lines.entries()) {
      ctx.beginPath();
      for(const [[x,y],[a,b]] of list){ctx.moveTo(x,y);ctx.lineTo(a,b);}
      if(i)ctx.setLineDash([6/zoom,3/zoom]);
      for(const [c,l] of [["black",3.8],["white",1.7]]) {
        ctx.lineWidth=l/zoom;
        ctx.strokeStyle=c;
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
  }
}
let station=1;
const stations=[...document.querySelectorAll("#cutaway button")];
function crossSection() {
  const frames=mode==="f" && window.sections[page.id];
  show("cutaway",!!frames);
  if(!frames)return;
  const frame=frames[station];
  stations.forEach((button,i)=>selected(button,station===i));
  el("planeXYZ").textContent="XYZ   "+frame.xyz.join("  ·  ")+"    /    1.21 mm";
  const image=new Image();
  const figures=["Native CT","Independent strip","VOLUTA v1.1",book.edition || "Refined"].map((title,i)=>{
    const figure=document.createElement("figure");
    const panel=document.createElement("canvas");
    panel.width=panel.height=516;
    figure.append(title,panel);
    image.addEventListener("load",()=>{
      const c=panel.getContext("2d");
      c.scale(4,4);
      c.drawImage(image,0,0);
      if(i===0)return;
      c.translate(.5,.5);
      c.beginPath();
      for(const [a,b] of frame.paths[i-1]){c.moveTo(...a);c.lineTo(...b);}
      c.lineCap="round";
      for(const [color,line] of [["black",1.6],["white",.75]]){
        c.strokeStyle=color;c.lineWidth=line;c.stroke();
      }
    });
    return figure;
  });
  document.querySelector(".cuts").replaceChildren(...figures);
  image.src=frame.image;
}
stations.forEach((button,i)=>button.onclick=()=>{station=i;crossSection();fit();});
function draw() {
  if(!dimension || !images || mode==="a")return;
  ctx.clearRect(0,0,width,height);
  const cut=Number(el("split").value)*width/100;
  function render(k,a,b) {
    ctx.save();
    ctx.beginPath();ctx.rect(a,0,b-a,height);ctx.clip();
    ctx.translate(x0,y0);ctx.scale(zoom,zoom);
    ctx.beginPath();ctx.rect(0,0,...dimension);ctx.clip();
    layer(k);
    ctx.restore();
  }
  render(left,0,split?cut:width);
  if(split) {
    render(right,cut,width);
    ctx.fillStyle="black";ctx.fillRect(cut-2,0,4,height);
    ctx.fillStyle="white";ctx.fillRect(cut-1,0,2,height);
  }
  if(mode==="f" && window.sections[page.id]){
    const [u,v]=window.sections[page.id][station].pixel;
    const x=x0+(u+.5)*zoom,y=y0+(v+.5)*zoom;
    ctx.save();
    ctx.beginPath();ctx.arc(x,y,8,0,2*Math.PI);
    for(const [color,line] of [["white",4],["black",1.5]]){
      ctx.strokeStyle=color;ctx.lineWidth=line;ctx.stroke();
    }
    ctx.fillStyle="black";ctx.fillRect(x+7,y-24,19,19);
    ctx.fillStyle="white";ctx.font="bold 13px system-ui";
    ctx.fillText(stations[station].textContent,x+12,y-10);
    ctx.restore();
  }
  if(pin) {
    const x=pin[0]*zoom+x0,y=pin[1]*zoom+y0;
    ctx.beginPath();ctx.arc(x,y,6,0,2*Math.PI);
    for(const [c,l]of [["black",4],["white",2]]){ctx.strokeStyle=c;ctx.lineWidth=l;ctx.stroke();}
    inspect(pin);
  }
  el("scale").textContent=mode==="t"?"1 grid step ≈ 150 µm":mode==="x"?"9.362 µm / pixel":"9.362 µm / flat pixel";
}
function inspect([x,y]) {
  const out=el("cursor");
  if(!dimension || !images || x<0 || y<0 || x>=dimension[0] || y>=dimension[1])return;
  if(mode==="x"){
    const [u,v]=page.xyz;
    out.textContent="XYZ   "+[u+Math.floor(x)-120,v+Math.floor(y)-120,page.frames[+el("z").value].z].join("  ·  ");
    return;
  }
  const i=Math.min(page.grid[0]-1,Math.round(y/page.stride));
  const j=Math.min(page.grid[1]-1,Math.round(x/page.stride));
  const offset=(i*page.grid[1]+j)*8;
  const xyz=[0,2,4].map((v,k)=>bytes.getUint16(offset+v,true)/(k===2?2:4));
  if(!xyz[2]){out.textContent="No surface at this grid sample";return;}
  const a=bytes.getUint8(offset+6),b=bytes.getUint8(offset+7);
  const gap=k=>k?((k-128)/8).toFixed(1):"—";
  const info=mode==="f"?"Radial Δ   "+gap(a)+" → "+gap(b)+" vx":
    "Move   "+((a-128)/40).toFixed(2)+" vx   ·   "+["","read","hole","stretch","uncertain"][b%8]+(b>=8?"   ·   check support":"");
  out.textContent="Sample XYZ  "+xyz.map(v=>v.toFixed(1)).join("  ·  ")+"    |    "+info;
}
function setOptions(id,items){
  el(id).replaceChildren(...items.map((s,i)=>new Option(s,i)));
}
function status(text="") {
  el("note").textContent=text;show("note",!!text);
}
function summary(){
  if(mode==="a")return;
  let text;
  if(mode==="f"){
    const s=page.stats;
    text="<strong>"+number(s.ct)+" CT pixels</strong> · "+number(s.common)+" shared rays. Median absolute radial gap to this strip in voxels, original "+(+s.original_median).toFixed(2)+", refined "+(+s.adjusted_median).toFixed(2)+".";
    const [h,w]=page.size;
    text+="<p>"+(w*.009362).toFixed(1)+" × "+(h*.009362).toFixed(1)+" mm. Reader V5 uses 21 native samples per pixel. Studio is projected from VOLUTA onto the same rays. Contrast is adjusted per crop. Darker gap pixels indicate larger differences.</p>";
  }else if(mode==="t"){
    const r=book.turns[seq[index]-1];
    text="<strong>"+number(r.vertices)+" vertices</strong> · "+(+r.fitted_cm2).toFixed(2)+" cm². M7 supported cell centres "+pct(r.old_centres,r.quads)+" → "+pct(r.new_centres,r.quads)+".";
    text+="<p>Studio ink stays in its original UV frame. Darker M7 values show stronger support. Displacement ranges from −3 to +3 voxels. Review shades from black to light show shared flags, new support flags, then source flags.</p>";
  }else{
    const code=traces[left];
    const a=page.paired.filter(s=>s.trace[0]===code);
    const n=total(a,"samples");
    if(n)text="<strong>"+number(n)+" matched samples</strong> · Below CT 70 on 11 interior planes, "+pct(total(a,"before70"),n)+" → "+pct(total(a,"after70"),n)+".";
    else text="The circle spans 144 voxels. The smaller trace number is solid, the larger one dashed. Empty regions were not interpolated.";
    text+="<p>T denotes VOLUTA, R the full-turn refinement. The independent strip starts from M7. Anchored paths use only the first and last CT planes in each group for local alignment. The middle 11 were reserved for measurement.</p>";
  }
  el("summary").innerHTML=text;
}
function updateModes(){
  selected(el("compare"),split);
  show("compareBox",split);show("planes",mode==="x");
  el("left").value=left;el("right").value=right;
  [...el("layers").children].forEach((node,i)=>selected(node,i===left));
  if(images){summary();draw();}
}
function showImages(sources,token) {
  const group=sources.map(s=>{const im=new Image();im.src=s;return im;});
  Promise.all(group.map(im=>im.decode())).then(()=>{
    if(generation!==token)return;
    images=group;
    dimension=mode==="x"?[241,241]:page.size.slice().reverse();
    status();crossSection();updateModes();fit();
  }).catch(()=>{if(generation===token)status("This image could not be decoded.");});
}
window.loadSheet=data=>{
  if(data.id!==pageId(mode,seq[index]))return;
  page=data;
  bytes=new DataView(Uint8Array.from(atob(page.data),c=>c.charCodeAt(0)).buffer);
  showImages(page.pictures,generation);
};
function select(j,reset=true) {
  const token=++generation;
  show("cutaway",false);
  if(reset)pin=null;
  index=(j+seq.length)%seq.length;
  el("pick").value=index;
  const value=seq[index];
  images=null;dimension=null;
  ctx.clearRect(0,0,width,height);
  status("Loading…");
  el("cursor").textContent="Move over the image for coordinates. Click to pin.";
  el("summary").replaceChildren();
  if(mode==="x") {
    page=sites[index];
    const frame=page.frames[+el("z").value];
    el("zval").textContent="Z "+frame.z;
    el("title").textContent=index<3?"W045–046 · Crossing "+value:"W047 · Crossing "+value;
    el("subtitle").textContent="Native CT   /   XYZ "+page.xyz.join(" · ")+"   /   "+(+el("z").value%12?"interior plane":"anchor plane");
    showImages([frame.image],token);
  }else{
    el("title").textContent=(mode==="t"?"Turn ":value>1000?"Long view · T":"Fibre study · T")+pad(value%1000);
    el("subtitle").textContent=mode==="f"?"Independent surface · CT and ink in one flat coordinate system":"VOLUTA v1.1 geometry · RectoBridge normal refinement";
    const script=document.createElement("script");
    script.src="assets/"+pageId(mode,value)+".js";
    script.onload=()=>script.remove();
    script.onerror=()=>{if(token===generation)status("Page missing. Keep the assets folder beside index.html.");script.remove();};
    document.body.append(script);
  }
}
function evidence() {
  const table=(columns,rows)=>'<div class="flow"><table><thead><tr>'+columns.map(c=>'<th>'+c+'</th>').join("")+"</tr></thead><tbody>"+rows.map(r=>"<tr>"+r.map(c=>"<td>"+c+"</td>").join("")+"</tr>").join("")+"</tbody></table></div>";
  const refs=[["Fitted · W023–035",23,35],["Buffer · W036–037",36,37],["Outside fit · W038–059",38,59],["All · W023–059",23,59]].map(([label,lo,hi])=>{
    const rows=book.refs.filter(r=>+r.winding>=lo && +r.winding<=hi);
    const n=total(rows,"points");
    return [label,number(n),pct(total(rows,"old3"),n),pct(total(rows,"fit3"),n),number(total(rows,"gained3")),number(total(rows,"lost3"))];
  });
  const groups=[["VOLUTA","C"],["Refined","A"],["Independent strip","B"]].map(([name,k])=>{
    const rows=sites.flatMap(s=>s.paired.filter(r=>r.trace[0]===k)),n=total(rows,"samples");
    const rate=t=>pct(total(rows,"before"+t),n)+" → "+pct(total(rows,"after"+t),n);
    return [name,number(n),rate(60),rate(70),rate(80)];
  });
  const fibres=(book.fibres || []).map(r=>[
    r.region==="other-fibres"?"Outside both lists":r.region, {fine:"Surface fit",hybrid:"Continuity",VOLUTA:"VOLUTA"}[r.model],
    number(r.fibres),number(r.samples),pct(r.turn25,r.samples),pct(r.um42,r.samples)
  ]);
  const trace=fibres.length?"<h2>Hand-traced fibres</h2><p>Continuity keeps slow position changes and restores local curvature. Surface fit follows the M7 signal more closely. The last group excludes every fibre in either comparison window.</p>"+
    table(["Fit slices","Geometry","Fibres","Samples","Within ¼ turn","Within 42 µm"],fibres):"";
  el("evidence").innerHTML="<h2>What changed in 118 turns</h2><p>Fraction of t2 points within three voxels of any triangle. Calibration used 13 inner windings. Prior development had access to the entire reference set.</p>"+
    table(["Region","Points","VOLUTA","Refined","Gained","Lost"],refs)+
    trace+
    "<h2>Checking the five crossings</h2><p>Fraction of samples below each CT intensity threshold, before and after anchoring. Each row has its own set of paired positions. A brighter trace can still be on the wrong layer.</p>"+
    table(["Input","Samples","Below 60","Below 70","Below 80"],groups)+
    "<h2>Independent whole scans</h2><p>These scans start from M7. The areas sum the charts before any claim of unique coverage. The control hides a cut inside a chart and checks whether the algorithm recovers its partner.</p>"+
    table(["Scan","M7 pitch","Maps","Sum (cm²)","Correct / tried","Possible"], book.scans.map(s=>[s.scan,"×"+s.scale,number(s.maps),(+s.area).toFixed(1),number(s.matched)+" / "+number(s.calls),number(s.possible)]));
}
function change(k,n) {
  show("cutaway",false);
  generation++;
  mode=k;
  images=null;
  dimension=null;
  ["f","x","a","t"].forEach(id=>selected(el(id),k===id));
  ["stage","tools","summary","info"].forEach(id=>show(id,k!=="a"));
  document.querySelector(".picker").hidden=k==="a";
  show("evidence",k==="a");
  if(k==="a"){
    show("compareBox",false);show("planes",false);
    el("title").textContent="Measurements";
    el("subtitle").textContent="Surface distance, sheet continuity and local checks";
    evidence();
    return;
  }
  seq=k==="f"?crops:k==="t"?Array.from({length:118},(_,i)=>i+1):[1,2,3,4,5];
  setOptions("pick",seq.map(v=>k==="x"?"Crossing "+v:"T"+pad(v%1000)+(v>1000?" · long":"")));
  setOptions("left",labels[k]);setOptions("right",labels[k]);
  left=k==="x"?2:0;right=k==="x"?5:1;split=k==="f";
  el("split").value=50;
  el("layers").replaceChildren(...labels[k].map((label,i)=>{
    const b=document.createElement("button");b.textContent=label;
    b.onclick=()=>{left=i;split=false;updateModes();};
    return b;
  }));
  size();updateModes();
  select(n===undefined?0:Math.max(0,seq.indexOf(n)));
}
for(const id of ["t","f","x","a"])el(id).onclick=()=>change(id,id==="t"?55:id==="f"?55:1);
el("pick").onchange=()=>select(+el("pick").value);
el("prev").onclick=()=>select(index-1);
el("next").onclick=()=>select(index+1);
el("z").oninput=()=>select(index,false);
el("left").onchange=()=>{left=+el("left").value;updateModes();};
el("right").onchange=()=>{right=+el("right").value;updateModes();};
el("split").oninput=draw;
el("toggle").onclick=()=>{hidden=!hidden;el("toggle").textContent=hidden?"Show traces":"Hide traces";draw();};
el("circle").onclick=()=>{circle=!circle;el("circle").textContent=circle?"Hide scoring area":"Show scoring area";draw();};
el("compare").onclick=()=>{split=!split;if(split && left===right)right=0;updateModes();};
el("fit").onclick=fit;
el("zoomin").onclick=()=>magnify(1.5);
el("zoomout").onclick=()=>magnify(1/1.5);
canvas.onpointerdown=e=>{
  if(!dimension)return;
  canvas.setPointerCapture(e.pointerId);
  drag=[...local(e),x0,y0];
};
canvas.onpointermove=e=>{
  const p=local(e);
  if(drag) {x0=p[0]-drag[0]+drag[2];y0=p[1]-drag[1]+drag[3];draw();}
  if(!pin)inspect(position(p));
};
canvas.onpointercancel=()=>drag=null;
canvas.onpointerup=e=>{
  const p=local(e);
  if(drag && Math.hypot(p[0]-drag[0],p[1]-drag[1])<3) {
    pin=pin?null:position(p);
    draw();
  }
  drag=null;
};
canvas.addEventListener("wheel",e=>{e.preventDefault();magnify(Math.pow(1.15,-Math.sign(e.deltaY)),local(e));},{passive:false});
window.addEventListener("keydown",e=>{
  if(mode==="a" || ["INPUT","SELECT"].includes(e.target.tagName))return;
  if(e.key==="ArrowLeft")select(index-1);
  if(e.key==="ArrowRight")select(index+1);
  if(e.key==="+")magnify(1.5);
  if(e.key==="-")magnify(1/1.5);
});
new ResizeObserver(size).observe(canvas);
el("credits").textContent=book.credit;
if(book.peer){
  const menu=el("edition");
  setOptions("edition",["Continuity","Surface fit"]);
  menu.value=book.edition==="Continuity"?"0":"1";
  menu.hidden=false;
  menu.onchange=()=>{
    const args=new URLSearchParams({mode,value:mode==="a"?0:seq[index],z:el("z").value,station});
    location.href="../"+encodeURIComponent(book.peer)+"/index.html?"+args;
  };
}
const args=new URLSearchParams(location.search);
const start=args.get("mode");
if(/^[012]$/.test(args.get("station")))station=Number(args.get("station"));
if(start==="x" && args.has("z"))el("z").value=args.get("z");
change(["x","a","t","f"].includes(start)?start:"f",args.has("value")?Number(args.get("value")):55);
