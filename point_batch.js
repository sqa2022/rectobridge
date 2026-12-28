/* Stream local CT cubes through the same solver as the offline page. */
"use strict";
const fs=require("node:fs");
const {volume,trace}=require("./point_trace.js");
function receive(size,allowEnd=false) {
  const bytes=Buffer.alloc(size);
  for(let cursor=0;cursor<size;) {
    const n=fs.readSync(0,bytes,cursor,size-cursor,null);
    if(!n && !cursor && allowEnd) return null;
    if(!n) throw Error("Truncated input");
    cursor+=n;
  }
  return bytes;
}
const model=new Float32Array(receive(37763*4).buffer);
const focus=process.argv.includes("--snap")?new Float32Array(receive(50401*4).buffer):null;
for(;;) {
  const buffer=receive(24,true);
  if(!buffer) break;
  const p=Array.from(new Float64Array(buffer.buffer));
  const ct=volume(receive(129**3),[129,129,129]);
  const start=performance.now();
  const result=trace(ct,p,model,5,focus);
  const values=new Float64Array([performance.now()-start,result.strength,...result.nodes.flat()]);
  const out=Buffer.from(values.buffer);
  for(let cursor=0;cursor<out.length;) cursor+=fs.writeSync(1,out,cursor,out.length-cursor);
}
