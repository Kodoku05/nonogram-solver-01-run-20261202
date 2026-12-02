import fs from 'node:fs';
import path from 'node:path';

// All limits count deterministic automaton work, never elapsed time.
const CAP = 257, TOTAL = 850000000;
function parse(text) {
  const a = text.replace(/\r/g, '').split('\n');
  let h = -1, dims;
  for (let i = 0; i < a.length; i++) {
    const v = a[i].match(/\d+/g);
    if (v && v.length >= 2) { h = i; dims = v.slice(0, 2).map(Number); break; }
  }
  if (!dims) return null;
  for (const counted of [false, true]) for (const swap of [false, true]) {
    const [w, z] = swap ? [dims[1], dims[0]] : dims;
    if (w < 1 || z < 1 || w > 1000 || z > 1000 || a.length < h + 1 + w + z) continue;
    const clues = []; let ok = true;
    for (let i = 0; i < w + z; i++) {
      let c = (a[h + 1 + i].match(/-?\d+/g) || []).map(Number);
      if (counted) { if (!c.length || c[0] !== c.length - 1) { ok = false; break; } c = c.slice(1); }
      if (c.length === 1 && c[0] === 0) c = [];
      if (c.some(x => x <= 0) || c.reduce((s, x) => s + x, 0) + Math.max(0, c.length - 1) > (i < z ? w : z)) { ok = false; break; }
      clues.push(c);
    }
    if (ok && clues.slice(0,z).flat().reduce((s,x)=>s+x,0) === clues.slice(z).flat().reduce((s,x)=>s+x,0)) return {w,h:z,clues};
  }
  return null;
}
function line(cells, clues) {
  const zero = [], one = [], starts = []; let s = 0;
  for (const c of clues) { starts.push(s); s += c + 1; }
  const terminal = s; zero.length = one.length = s + 1; zero.fill(-1); one.fill(-1);
  for (let k=0;k<clues.length;k++) {
    const b=starts[k], c=clues[k]; zero[b]=b;
    for(let j=0;j<c;j++) one[b+j]=b+j+1;
    zero[b+c]= k+1<clues.length ? starts[k+1] : terminal;
  }
  zero[terminal]=terminal;
  const accept = [terminal]; if(clues.length) accept.push(starts.at(-1)+clues.at(-1));
  const n=cells.length, size=s+1;
  // Restrict each position to states reachable even on an unconstrained line.
  const reach=Array.from({length:n+1},()=>new Uint8Array(size)); reach[0][0]=1;
  for(let i=0;i<n;i++) for(let t=0;t<size;t++) if(reach[i][t]) {
    if(zero[t]>=0) reach[i+1][zero[t]]=1;
    if(one[t]>=0) reach[i+1][one[t]]=1;
  }
  const back=Array.from({length:n+1},()=>new Uint8Array(size)); for(const t of accept) back[n][t]=1;
  for(let i=n-1;i>=0;i--) for(let t=0;t<size;t++) back[i][t]=+(zero[t]>=0&&back[i+1][zero[t]] || one[t]>=0&&back[i+1][one[t]]);
  const active=reach.map((r,i)=>Int32Array.from([...r.keys()].filter(t=>r[t]&&back[i][t])));
  const work=active.reduce((sum,a)=>sum+a.length,0);
  return {cells,zero:Int32Array.from(zero),one:Int32Array.from(one),accept,n,size,active,work,
    f:new Float64Array((n+1)*size),b:new Float64Array((n+1)*size),p:new Float64Array(n),count:CAP, bf:new Uint8Array((n+1)*size), bb:new Uint8Array((n+1)*size), weights:new Float64Array(n)};
}
class Solver {
  constructor(p) {
    Object.assign(this,p); this.area=p.w*p.h; this.lines=[]; this.used=0; this.limit=0;
    for(let r=0;r<p.h;r++) this.lines.push(line(Array.from({length:p.w},(_,c)=>r*p.w+c),p.clues[r]));
    for(let c=0;c<p.w;c++) this.lines.push(line(Array.from({length:p.h},(_,r)=>r*p.w+c),p.clues[p.h+c]));
    this.best=new Int8Array(this.area).fill(-1); this.bestN=0; this.bestBad=Infinity; this.solved=null; this.hash=p.clues.flat().reduce((h,x)=>Math.imul(h^x,16777619)>>>0,2166136261);
  }
  dp(l,g,weights=null) {
    const {n,size:S,zero:z,one:o,active:A,f,b,cells}=l;
    this.used+=l.work*3;
    if(this.used>this.limit) return -1;
    for(let i=0;i<=n;i++) for(const t of A[i]) { f[i*S+t]=0; b[i*S+t]=0; }
    f[0]=1;
    for(let i=0;i<n;i++) {
      const v=g[cells[i]], off=i*S, next=off+S, q=weights&&v<0?weights[i]:0.5;
      const w0=weights&&v<0?1-q:1, w1=weights&&v<0?q:1;
      for(const t of A[i]) {
        const x=f[off+t]; if(!x) continue;
        if(v!==1 && z[t]>=0) f[next+z[t]]+=x*w0;
        if(v!==0 && o[t]>=0) f[next+o[t]]+=x*w1;
      }
      if(weights) {
        let scale=0;for(const t of A[i+1])if(f[next+t]>scale)scale=f[next+t];
        if(scale>0)for(const t of A[i+1])f[next+t]/=scale;
      }
    }
    let count=0; for(const t of l.accept) { b[n*S+t]=1; count+=f[n*S+t]; }
    if(!count) return 0;
    for(let i=n-1;i>=0;i--) {
      const v=g[cells[i]], off=i*S, next=off+S, q=weights&&v<0?weights[i]:0.5;
      const w0=weights&&v<0?1-q:1, w1=weights&&v<0?q:1; let a0=0,a1=0;
      for(const t of A[i]) {
        const x=v!==1&&z[t]>=0?b[next+z[t]]:0, y=v!==0&&o[t]>=0?b[next+o[t]]:0;
        b[off+t]=x*w0+y*w1; a0+=f[off+t]*x; a1+=f[off+t]*y;
      }
      // Extrinsic probabilities exclude the incoming weight at this cell.
      l.p[i]=a1/(a0+a1);
      if(weights) {
        let scale=0;for(const t of A[i])if(b[off+t]>scale)scale=b[off+t];
        if(scale>0)for(const t of A[i])b[off+t]/=scale;
      }
    }
    l.count=Math.min(CAP,count); return 1;
  }
  boolean(l,g) {
    const {n,size:S,zero:z,one:o,active:A,bf:f,bb:b,cells}=l;
    this.used+=l.work*2;
    if(this.used>this.limit)return -1;
    f.fill(0);b.fill(0);f[0]=1;
    for(let i=0;i<n;i++) {
      const v=g[cells[i]],off=i*S,next=off+S;
      for(const t of A[i])if(f[off+t]) {
        if(v!==1&&z[t]>=0)f[next+z[t]]=1;
        if(v!==0&&o[t]>=0)f[next+o[t]]=1;
      }
    }
    let possible=0;
    for(const t of l.accept){b[n*S+t]=1;possible|=f[n*S+t];}
    if(!possible)return 0;
    for(let i=n-1;i>=0;i--) {
      const v=g[cells[i]],off=i*S,next=off+S;let a0=0,a1=0;
      for(const t of A[i]) {
        const x=v!==1&&z[t]>=0?b[next+z[t]]:0,y=v!==0&&o[t]>=0?b[next+o[t]]:0;
        b[off+t]=x|y;
        if(f[off+t]){a0|=x;a1|=y;}
      }
      l.p[i]=a0?(a1?0.5:0):1;
    }
    return 1;
  }
  propagate(g,seeds=null) {
    const q=seeds?seeds.slice():this.lines.map((_,i)=>i), queued=new Uint8Array(this.lines.length);
    for(const i of q) queued[i]=1;
    for(let head=0;head<q.length;head++) {
      const id=q[head]; queued[id]=0; const l=this.lines[id], result=this.boolean(l,g);
      if(result!==1) return result;
      for(let j=0;j<l.n;j++) if(g[l.cells[j]]<0 && (l.p[j]===0||l.p[j]===1)) {
        const cell=l.cells[j]; g[cell]=l.p[j]===1?1:0;
        const other=id<this.h ? this.h+cell%this.w : Math.floor(cell/this.w);
        if(!queued[other]) { queued[other]=1; q.push(other); }
      }
    }
    return 1;
  }
  remember(g) {
    let n=0; for(const v of g) if(v>=0)n++;
    if(n>this.bestN) { this.bestN=n; this.best=g.slice(); }
    if(n===this.area) { this.solved=g.slice(); return true; } return false;
  }
  candidates(g) {
    for(const l of this.lines)if(this.dp(l,g)!==1)return [];
    // Union unknown cells sharing a still ambiguous line.
    const parent=Int32Array.from({length:this.area},(_,i)=>i), sizes=new Int32Array(this.area);
    const root=x=>{while(parent[x]!==x){parent[x]=parent[parent[x]];x=parent[x];}return x;};
    for(const l of this.lines) if(l.count>1) {
      let first=-1; for(const c of l.cells) if(g[c]<0) {if(first<0)first=c;else {const a=root(first),b=root(c);if(a!==b)parent[b]=a;}}
    }
    for(let c=0;c<this.area;c++)if(g[c]<0)sizes[root(c)]++;
    const order=this.lines.map((l,i)=>({l,i})).filter(x=>x.l.count>1).sort((a,b)=>a.l.count-b.l.count||a.i-b.i);
    let min=Infinity; for(let c=0;c<this.area;c++)if(g[c]<0)min=Math.min(min,sizes[root(c)]);
    const out=[],seen=new Uint8Array(this.area);
    for(const {l} of order) {
      const local=[];
      for(let j=0;j<l.n;j++) {const c=l.cells[j];if(g[c]<0&&sizes[root(c)]===min&&!seen[c])local.push({c,p:l.p[j],balance:Math.min(l.p[j],1-l.p[j])});}
      local.sort((a,b)=>b.balance-a.balance||a.c-b.c);
      for(const x of local) {seen[x.c]=1;out.push(x);} if(out.length>=32)break;
    }
    return out;
  }
  belief(g, iterations, prior) {
    // Sum-product messages from each row and column; only guide exact branches.
    const a=prior?prior[0]:new Float64Array(this.area).fill(0.5);
    const b=prior?prior[1]:new Float64Array(this.area).fill(0.5);
    for(let it=0;it<iterations;it++) {
      let delta=0;
      for(let id=0;id<this.lines.length;id++) {
        const l=this.lines[id], incoming=id<this.h?b:a, outgoing=id<this.h?a:b;
        const weights=l.weights; for(let j=0;j<l.n;j++)weights[j]=incoming[l.cells[j]];
        const r=this.dp(l,g,weights); if(r!==1)return {messages:[a,b],done:false};
        for(let j=0;j<l.n;j++) {
          const c=l.cells[j]; if(g[c]>=0)continue;
          const v=Math.max(1e-7,Math.min(1-1e-7,l.p[j]));
          const next=outgoing[c]*this.damping+v*(1-this.damping); delta=Math.max(delta,Math.abs(next-outgoing[c])); outgoing[c]=next;
        }
      }
      if(delta<0.00001)break;
    }

    return {messages:[a,b],done:true};
  }
  search(budget,variant=0) {
    const end=this.used+budget, configs=[
      {threshold:0.999,cap:300,top:25,damping:0.25},
      {threshold:2,cap:50,top:50,damping:0.5},
      {threshold:2,cap:10,top:10,damping:0.1},
      {threshold:0.995,cap:500,top:25,damping:0.35}
    ];
    const chunk=80000000;
    const copyMessages=m=>m?[m[0].slice(),m[1].slice()]:null;
    const unknownCount=g=>{let n=0;for(const v of g)if(v<0)n++;return n;};
    const backtrack=frames=>{
      while(frames.length) {
        const f=frames[frames.length-1];let k=-1;
        for(let i=f.decisions.length-1;i>=0;i--)if(!f.decisions[i].flipped){k=i;break;}
        if(k<0){frames.pop();continue;}
        f.decisions[k].flipped=true;
        const g=f.g.slice(),seeds=[];
        for(let i=0;i<=k;i++) {
          const d=f.decisions[i];g[d.c]=d.flipped?1-d.v:d.v;
          seeds.push(Math.floor(d.c/this.w),this.h+d.c%this.w);
        }
        const status=this.propagate(g,seeds);
        return {g,msg:copyMessages(f.msg),status};
      }
      return null;
    };
    const probe=(g,unknown,baseLimit)=>{
      const opts=this.candidates(g);if(this.used>=baseLimit)return {status:-1};
      let best=null,tries=unknown<250?10:4;
      for(const x of opts.slice(0,tries)) {
        const sides=[],results=[],growth=[];
        let interrupted=false;
        for(let v=0;v<2;v++) {
          const t=g.slice();t[x.c]=v;const oldLimit=this.limit;
          this.limit=Math.min(baseLimit,this.used+2500000);
          const r=this.propagate(t,[Math.floor(x.c/this.w),this.h+x.c%this.w]);
          this.limit=oldLimit;sides.push(t);results.push(r);
          if(r<0){interrupted=true;break;}
          let gain=0;for(let j=0;j<this.area;j++)if(t[j]>=0&&g[j]<0)gain++;
          growth.push(gain);
        }
        if(interrupted)return {status:-1};
        if(results[0]===0&&results[1]===0)return {status:0};
        if(results[0]===0||results[1]===0) {
          return {g:sides[results[0]===0?1:0],status:1,forced:true};
        }
        let changed=false;
        for(let j=0;j<this.area;j++)if(g[j]<0&&sides[0][j]===sides[1][j]&&sides[0][j]>=0){g[j]=sides[0][j];changed=true;}
        if(changed)return {g,status:this.propagate(g),forced:true};
        const score=Math.min(growth[0],growth[1])*10000+growth[0]+growth[1];
        if(!best||score>best.score)best={c:x.c,p:x.p,sides,score,growth};
      }
      return {status:1,best};
    };
    let state=this.searchState;
    if(!state) {
      const g=new Int8Array(this.area).fill(-1);
      const oldLimit=this.limit;this.limit=end;
      const status=this.propagate(g);this.limit=oldLimit;
      state=this.searchState={g,msg:null,frames:[],status,needPropagate:status<0,chunks:0,rootRestarts:0,variantBase:variant};
    } else state.variantBase=(state.variantBase+variant)%configs.length;
    while(this.used<end&&!this.solved) {
      const start=this.used,config=configs[(state.variantBase+state.chunks)%configs.length];
      this.limit=Math.min(end,start+chunk);this.damping=config.damping;
      let {g,msg,frames,status}=state;
      if(state.needPropagate) {
        const chunkLimit=this.limit;this.limit=end;status=this.propagate(g);this.limit=chunkLimit;
        state.needPropagate=status<0;
      }
      while(this.used<this.limit&&!this.solved) {
        if(status===0) {
          const bt=backtrack(frames);
          if(!bt) {
            state.rootRestarts++;
            g=new Int8Array(this.area).fill(-1);msg=null;frames=[];status=this.propagate(g);
            if(status===0)break;
            continue;
          }
          g=bt.g;msg=bt.msg;status=bt.status;continue;
        }
        if(status<0)break;
        if(this.remember(g))break;
        const unknown=unknownCount(g);
        const configIndex=unknown<1200?2:unknown<2500?1:(state.variantBase+state.chunks)%configs.length;
        const activeConfig=configs[configIndex];this.damping=activeConfig.damping;
        const bp=this.belief(g,msg?(this.area>=4900?4:8):(this.area>=4900?40:60),msg);msg=bp.messages;
        if(!bp.done){status=-1;break;}
        const cells=[];
        for(let c=0;c<this.area;c++)if(g[c]<0) {
          const a=msg[0][c],b=msg[1][c],p=a*b/(a*b+(1-a)*(1-b));
          cells.push({c,p,confidence:Math.max(p,1-p)});
        }
        const tieRank=c=>((Math.imul(c+1,2654435761)^this.hash^Math.imul(configIndex+1,2246822519))>>>0);
        cells.sort((a,b)=>b.confidence-a.confidence||tieRank(a.c)-tieRank(b.c));
        if(!cells.length)break;
        let batch=cells.filter(x=>x.confidence>=activeConfig.threshold).slice(0,activeConfig.cap);
        if(!batch.length)batch=cells.slice(0,activeConfig.top);
        const maxConfidence=batch[0].confidence;
        if(maxConfidence<0.97||unknown<250) {
          const tested=probe(g,unknown,this.limit);
          if(tested.status===0){status=0;continue;}
          if(tested.status<0){status=-1;break;}
          if(tested.forced){g=tested.g;status=tested.status;continue;}
          if(unknown<250&&tested.best) {
            const x=tested.best;let preferred=x.growth[1]>x.growth[0]?1:x.growth[1]<x.growth[0]?0:(x.p>=0.5?1:0);
            const frame={g:g.slice(),msg:copyMessages(msg),decisions:[{c:x.c,v:preferred,confidence:0.5,flipped:false}]};
            frames.push(frame);g=x.sides[preferred];status=1;continue;
          }
        }
        batch.sort((a,b)=>b.confidence-a.confidence||tieRank(a.c)-tieRank(b.c));
        const frame={g:g.slice(),msg:copyMessages(msg),decisions:batch.map(x=>({c:x.c,v:x.p>=0.5?1:0,confidence:x.confidence,flipped:false}))};
        frames.push(frame);
        const seeds=[];for(const d of frame.decisions){g[d.c]=d.v;seeds.push(Math.floor(d.c/this.w),this.h+d.c%this.w);}
        status=this.propagate(g,seeds);
      }
      state.g=g;state.msg=msg;state.frames=frames;state.status=status;
      state.needPropagate=status<0;
      state.chunks++;
      if(this.used===start)break;
    }
    this.limit=end;
  }
  placements(l,g,cap=4) {
    if(this.dp(l,g)!==1)return [];
    const out=[],todo=[{i:0,s:0,a:[]}],S=l.size;
    while(todo.length&&out.length<cap) {
      const x=todo.pop(); if(x.i===l.n){out.push(x.a);continue;}
      for(const v of [0,1]) {
        if(g[l.cells[x.i]]>=0&&g[l.cells[x.i]]!==v)continue;
        const t=(v?l.one:l.zero)[x.s];
        if(t>=0&&l.b[(x.i+1)*S+t])todo.push({i:x.i+1,s:t,a:[...x.a,v]});
      }
    }
    return out;
  }
  fallback() {
    this.limit=this.used+15000000;let g=this.best.slice();
    for(let round=0;round<this.area&&this.used<this.limit;round++) {
      const choices=this.lines.filter(l=>l.cells.some(c=>g[c]<0)).sort((a,b)=>a.count-b.count);
      if(!choices.length)break;const l=choices[0]; let chosen=null;
      for(const p of this.placements(l,g)) {
        const t=g.slice();l.cells.forEach((c,j)=>t[c]=p[j]);
        if(this.propagate(t)===1){chosen=t;break;}
      }
      if(!chosen)break;g=chosen;
    }
    if(!g.includes(-1))return g;
    const votes=new Float64Array(this.area),counts=new Uint8Array(this.area);
    for(const l of this.lines)if(this.dp(l,g)===1)l.cells.forEach((c,j)=>{votes[c]+=l.p[j];counts[c]++;});
    for(let c=0;c<this.area;c++)if(g[c]<0)g[c]=votes[c]>=counts[c]*0.5?1:0;
    return g;
  }
}
const input=process.env.MAKEFUN_INPUT_DIR||'/input', output=process.env.MAKEFUN_OUTPUT_DIR||'/output';
let ids;try{ids=fs.readdirSync(input,{withFileTypes:true}).filter(x=>x.isDirectory()).map(x=>x.name).sort();}
catch{ids=Array.from({length:10},(_,i)=>'i'+String(i+1).padStart(3,'0'));}
const puzzles=[];
for(const id of ids)try{const p=parse(fs.readFileSync(path.join(input,id,'puzzle.txt'),'utf8'));if(p)puzzles.push({id,s:new Solver(p)});}catch{}
const weight=puzzles.reduce((n,x)=>n+x.s.area+400,0);let spent=0;
for(const {s} of puzzles){s.search(Math.floor(TOTAL*0.5*(s.area+400)/weight));spent+=s.used;}
const pending=puzzles.filter(x=>!x.s.solved).sort((a,b)=>(a.s.area-a.s.bestN)/a.s.area-(b.s.area-b.s.bestN)/b.s.area||b.s.area-a.s.area||a.id.localeCompare(b.id));
for(let i=0;i<pending.length;i++) {const s=pending[i].s,before=s.used;s.search(Math.max(0,Math.floor((TOTAL-spent)/(pending.length-i))),1);spent+=s.used-before;}
for(const {id,s} of puzzles) {
  const g=s.solved||s.fallback();let text='';
  for(let r=0;r<s.h;r++){for(let c=0;c<s.w;c++)text+=g[r*s.w+c]===1?'#':'.';text+='\n';}
  fs.mkdirSync(path.join(output,id),{recursive:true});fs.writeFileSync(path.join(output,id,'solution.txt'),text);
}
