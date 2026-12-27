// Self-contained TIFXYZ export. No code or data leaves the browser.
function tiffPlane(width, height, values) {
  // Single uncompressed strip, IEEE float32, top-left origin, black is zero.
  const tags = [
    [256,4,width], [257,4,height], [258,3,32], [259,3,1], [262,3,1],
    [273,4,0], [277,3,1], [278,4,height], [279,4,values.byteLength], [339,3,3]
  ];
  const offset = 8 + 2 + 12*tags.length + 4 + 2;
  tags[5][2] = offset;
  const bytes = new Uint8Array(offset + values.byteLength);
  const view = new DataView(bytes.buffer);
  view.setUint16(0,0x4949,true);
  view.setUint16(2,42,true);
  view.setUint32(4,8,true);
  view.setUint16(8,tags.length,true);
  tags.forEach(([tag,type,val],i) => {
    const pos = 10+12*i;
    view.setUint16(pos,tag,true);
    view.setUint16(pos+2,type,true);
    view.setUint32(pos+4,1,true);
    view.setUint32(pos+8,val,true);
  });
  values.forEach((v,i) => view.setFloat32(offset+4*i,v,true));
  return bytes;
}

function crc32(bytes) {
  let c = -1;
  for (const byte of bytes) {
    c ^= byte;
    for (let i=0;i<8;i++) c = (c>>>1) ^ ((c&1) ? 0xedb88320 : 0);
  }
  return (c ^ -1) >>> 0;
}

// A small stored ZIP of one segment. All member names are ASCII.
function zipFolder(files) {
  const body = [], directory = [];
  let start = 0, size = 0;
  for (const [path,bytes] of files) {
    const name = new TextEncoder().encode(path);
    const local = new Uint8Array(30+name.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0,0x04034b50,true);
    lv.setUint16(4,20,true);
    lv.setUint16(12,33,true);
    lv.setUint32(14,crc32(bytes),true);
    lv.setUint32(18,bytes.length,true);
    lv.setUint32(22,bytes.length,true);
    lv.setUint16(26,name.length,true);
    local.set(name,30);
    const central = new Uint8Array(46+name.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0,0x02014b50,true);
    cv.setUint16(4,20,true);
    central.set(local.subarray(4,30),6);
    cv.setUint32(42,start,true);
    central.set(name,46);
    body.push(local,bytes);
    directory.push(central);
    start += local.length + bytes.length;
    size += central.length;
  }
  const end = new Uint8Array(22);
  const ev = new DataView(end.buffer);
  ev.setUint32(0,0x06054b50,true);
  ev.setUint16(8,files.length,true);
  ev.setUint16(10,files.length,true);
  ev.setUint32(12,size,true);
  ev.setUint32(16,start,true);
  return new Blob([...body,...directory,end],{type:"application/zip"});
}

function segmentFile(data, xyz, labels, accepted, review) {
  const root = data.id+(review ? "-candidate.tifxyz" : "-reviewed"), count = data.w*data.h;
  const low = [Infinity,Infinity,Infinity], high = [-Infinity,-Infinity,-Infinity];
  const files = [];
  for (let k=0;k<3;k++) {
    const plane = new Float32Array(count);
    for (let i=0;i<count;i++) {
      const keep = xyz[3*i+2]>0 && (!labels[i] || accepted.has(labels[i]));
      const v = keep ? xyz[3*i+k] : -1;
      plane[i] = v;
      if (keep) {
        low[k] = Math.min(low[k],v);
        high[k] = Math.max(high[k],v);
      }
    }
    files.push([root+"/"+"xyz"[k]+".tif",tiffPlane(data.w,data.h,plane)]);
  }
  const text = str => new TextEncoder().encode(str);
  const scale = data.scale ?? 0.5;
  const meta = {format:"tifxyz",type:"seg",scale:[scale,scale],uuid:root,bbox:[low,high]};
  files.push([root+"/meta.json",text(JSON.stringify(meta,null,2))]);
  const selection = review ?? {id:data.id,components:[...accepted]};
  files.push(["selection.json",text(JSON.stringify(selection))]);
  files.push(["LICENSE.txt",text(document.getElementById("license").textContent)]);
  return zipFolder(files);
}
