import fs from 'node:fs';
import path from 'node:path';

// All limits count deterministic automaton work, never elapsed time.
const CAP = 257, TOTAL = 2600000000;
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
    f:new Float64Array((n+1)*size),b:new Float64Array((n+1)*size),p:new Float64Array(n),count:CAP};
}
class Solver {
  constructor(p) {
    Object.assign(this,p); this.area=p.w*p.h; this.lines=[]; this.used=0; this.limit=0;
    for(let r=0;r<p.h;r++) this.lines.push(line(Array.from({length:p.w},(_,c)=>r*p.w+c),p.clues[r]));
    for(let c=0;c<p.w;c++) this.lines.push(line(Array.from({length:p.h},(_,r)=>r*p.w+c),p.clues[p.h+c]));
    this.best=new Int8Array(this.area).fill(-1); this.bestN=0; this.bestBad=Infinity; this.solved=null;
  }
  dp(l,g,weights=null) {
    const {n,size:S,zero:z,one:o,active:A,f,b,cells}=l;
    this.used+=l.work*3;
    if(this.used>this.limit) return -1;
    for(let i=0;i<=n;i++) for(const t of A[i]) { f[i*S+t]=0; b[i*S+t]=0; }
    f[0]=1;
    for(let i=0;i<n;i++) {
      const v=g[cells[i]], off=i*S, next=off+S, q=weights?weights[i]:0.5;
      const w0=weights?1-q:1, w1=weights?q:1;
      for(const t of A[i]) {
        const x=f[off+t]; if(!x) continue;
        if(v!==1 && z[t]>=0) f[next+z[t]]+=x*w0;
        if(v!==0 && o[t]>=0) f[next+o[t]]+=x*w1;
      }
    }
    let count=0; for(const t of l.accept) { b[n*S+t]=1; count+=f[n*S+t]; }
    if(!count) return 0;
    for(let i=n-1;i>=0;i--) {
      const v=g[cells[i]], off=i*S, next=off+S, q=weights?weights[i]:0.5;
      const w0=weights?1-q:1, w1=weights?q:1; let a0=0,a1=0;
      for(const t of A[i]) {
        const x=v!==1&&z[t]>=0?b[next+z[t]]:0, y=v!==0&&o[t]>=0?b[next+o[t]]:0;
        b[off+t]=x*w0+y*w1; a0+=f[off+t]*x; a1+=f[off+t]*y;
      }
      // Extrinsic probabilities exclude the incoming weight at this cell.
      l.p[i]=a1/(a0+a1);
    }
    l.count=Math.min(CAP,count); return 1;
  }
  propagate(g,seeds=null) {
    const q=seeds?seeds.slice():this.lines.map((_,i)=>i), queued=new Uint8Array(this.lines.length);
    for(const i of q) queued[i]=1;
    for(let head=0;head<q.length;head++) {
      const id=q[head]; queued[id]=0; const l=this.lines[id], result=this.dp(l,g);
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
    const a=prior?prior[0].slice():new Float64Array(this.area).fill(0.5);
    const b=prior?prior[1].slice():new Float64Array(this.area).fill(0.5);
    for(let it=0;it<iterations;it++) {
      let delta=0;
      for(let id=0;id<this.lines.length;id++) {
        const l=this.lines[id], incoming=id<this.h?b:a, outgoing=id<this.h?a:b;
        const weights=Float64Array.from(l.cells,c=>incoming[c]);
        const r=this.dp(l,g,weights); if(r!==1)return {messages:[a,b],done:false};
        for(let j=0;j<l.n;j++) {
          const c=l.cells[j]; if(g[c]>=0)continue;
          const v=Math.max(0.00001,Math.min(0.99999,l.p[j]));
          const next=outgoing[c]*0.25+v*0.75; delta=Math.max(delta,Math.abs(next-outgoing[c])); outgoing[c]=next;
        }
      }
      if(delta<0.0001)break;
    }
    // Weighted DPs overwrite placement counts; restore exact statistics.
    for(const l of this.lines) if(this.dp(l,g)!==1)return {messages:[a,b],done:false};
    return {messages:[a,b],done:true};
  }
  search(budget,variant=0) {
    this.limit=this.used+budget;
    if(!this.stack) this.stack=[{g:new Int8Array(this.area).fill(-1),msg:null,depth:0}];
    const stack=this.stack;
    if(variant&&!this.variantStarted){stack.push({g:new Int8Array(this.area).fill(-1),msg:null,depth:0});this.variantStarted=true;}
    while(stack.length && this.used<this.limit && !this.solved) {
      const node=stack.pop(),g=node.g; let status=this.propagate(g); if(status!==1)continue;
      if(this.remember(g))break;
      let candidates=this.candidates(g), branch=null;
      // Failed literals and common consequences, with bounded local work.
      const unknown=this.area-this.bestN, probeCount=unknown<180?10:0;
      let forced=false;
      for(const x of candidates.slice(0,probeCount)) {
        const sides=[],results=[],growth=[]; const baseLimit=this.limit;
        for(let v=0;v<2;v++) {
          const t=g.slice();t[x.c]=v;this.limit=Math.min(baseLimit,this.used+2500000);
          const r=this.propagate(t,[Math.floor(x.c/this.w),this.h+x.c%this.w]);
          sides.push(t);results.push(r);let n=0;for(let i=0;i<t.length;i++)if(t[i]>=0&&g[i]<0)n++;growth.push(n);
        }
        this.limit=baseLimit;
        if(results[0]===0&&results[1]===0){status=0;break;}
        if(results[0]===0||results[1]===0) {
          g.set(sides[results[0]===0?1:0]);forced=true;break;
        }
        if(results[0]===1&&results[1]===1) {
          for(let c=0;c<this.area;c++) if(g[c]<0&&sides[0][c]===sides[1][c]&&sides[0][c]>=0){g[c]=sides[0][c];forced=true;}
          const score=Math.min(...growth)*10000+growth[0]+growth[1];
          if(!branch||score>branch.score)branch={c:x.c,v:growth[1]>growth[0]?1:0,score,sides};
          if(forced)break;
        }
      }
      if(status===0)continue;
      if(forced){stack.push({g,msg:node.msg,depth:node.depth});continue;}
      if(this.used>=this.limit)break;
      const localUnknown=g.reduce((n,v)=>n+(v<0),0);
      let msg=node.msg;
      if(localUnknown>120) {
        const bp=this.belief(g,node.depth===0?40:2,msg); msg=bp.messages;
        if(!bp.done)continue;
        const work=g.slice(); let live=true,decisions=0;
        for(let step=0;step<40;step++) {
          const opts=this.candidates(work); let best=null;
          for(const x of opts) {
            const a=msg[0][x.c],b=msg[1][x.c],p=a*b/(a*b+(1-a)*(1-b));
            const confidence=Math.abs(p-0.5);
            if(!best||confidence>best.score)best={c:x.c,v:p>0.5?1:0,score:confidence};
          }
          if(!best)break;
          let preferred=best.v;
          if(variant&&node.depth+step<40)preferred=1-preferred;
          const alt=work.slice(); alt[best.c]=1-preferred;
          stack.push({g:alt,msg,depth:node.depth+step+1});
          work[best.c]=preferred; decisions++;
          const r=this.propagate(work,[Math.floor(best.c/this.w),this.h+best.c%this.w]);
          if(r!==1){live=false;break;}
          if(this.remember(work))break;
        }
        if(live&&!this.solved&&decisions)stack.push({g:work,msg,depth:node.depth+decisions});
        continue;
      }
      if(!branch) {const x=candidates[0];if(!x)continue;branch={c:x.c,v:x.p>=0.5?1:0};}
      let first=branch.v;if(variant&&node.depth<40)first=1-first;
      for(const v of [1-first,first]) {
        const t=branch.sides?branch.sides[v].slice():g.slice();t[branch.c]=v;
        stack.push({g:t,msg,depth:node.depth+1});
      }
    }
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
