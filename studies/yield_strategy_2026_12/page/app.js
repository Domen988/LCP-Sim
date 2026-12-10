"use strict";
{
const DATA=/*DATA*/null;
const $=id=>document.getElementById(id);
const D2R=Math.PI/180,R2D=180/Math.PI;
const LAT=-25.8633,LON=26.8983,ROT=5.35,W=1.46,TH=0.15,PIV=0.38,MINEL=15,TZH=2,H0=1.25,P0=1.70,CLR=0.05;
const MON=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const wrap180=a=>((a+180)%360+360)%360-180;
let cssCache={};
const css=n=>cssCache[n]||(cssCache[n]=getComputedStyle(document.documentElement).getPropertyValue(n).trim());
function rgb(v){const c=document.createElement('canvas').getContext('2d');c.fillStyle=v;const h=c.fillStyle;return [parseInt(h.slice(1,3),16),parseInt(h.slice(3,5),16),parseInt(h.slice(5,7),16)];}
function setup(c){const r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;const w=Math.max(1,Math.round(r.width*d)),h=Math.max(1,Math.round(r.height*d));if(c.width!==w||c.height!==h){c.width=w;c.height=h;}const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,r.width,r.height);return [g,r.width,r.height];}
const hhmmss=s=>{s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return String(h).padStart(2,'0')+':'+String(m).padStart(2,'0')+':'+String(s%60).padStart(2,'0');};
const hhmm=s=>hhmmss(Math.round(s/60)*60).slice(0,5);
const compass=az=>['N','NE','E','SE','S','SW','W','NW'][Math.round((((az%360)+360)%360)/45)%8];
const f1=x=>x.toFixed(1),f2=x=>x.toFixed(2);

/* ================= sun position (NOAA equations, true elevation) ================= */
function sun(t){
  const T=(t/86400000+2440587.5-2451545)/36525;
  const L0=(280.46646+T*(36000.76983+T*0.0003032))%360,L0r=L0*D2R;
  const M=(357.52911+T*(35999.05029-0.0001537*T))*D2R;
  const e=0.016708634-T*(0.000042037+0.0000001267*T);
  const C=Math.sin(M)*(1.914602-T*(0.004817+0.000014*T))+Math.sin(2*M)*(0.019993-0.000101*T)+Math.sin(3*M)*0.000289;
  const om=(125.04-1934.136*T)*D2R;
  const lam=(L0+C-0.00569-0.00478*Math.sin(om))*D2R;
  const eps=(23+(26+(21.448-T*(46.815+T*(0.00059-T*0.001813)))/60)/60+0.00256*Math.cos(om))*D2R;
  const dec=Math.asin(Math.sin(eps)*Math.sin(lam));
  const y=Math.tan(eps/2)**2;
  const eq=4*R2D*(y*Math.sin(2*L0r)-2*e*Math.sin(M)+4*e*y*Math.sin(M)*Math.cos(2*L0r)-0.5*y*y*Math.sin(4*L0r)-1.25*e*e*Math.sin(2*M));
  const mins=(((t%86400000)+86400000)%86400000)/60000;
  const haDeg=((mins+eq+4*LON)%1440+1440)%1440/4-180,ha=haDeg*D2R,la=LAT*D2R;
  const el=Math.asin(clamp(Math.sin(la)*Math.sin(dec)+Math.cos(la)*Math.cos(dec)*Math.cos(ha),-1,1));
  const az=Math.atan2(-Math.cos(dec)*Math.sin(ha),Math.cos(la)*Math.sin(dec)-Math.sin(la)*Math.cos(dec)*Math.cos(ha))*R2D;
  return {az:(az%360+360)%360,g:wrap180(az-ROT),el:el*R2D,dec:dec*R2D,ha:haDeg};
}
function solarNoon(t){let tn=t-sun(t).ha*240000;tn-=sun(tn).ha*240000;return tn;}

/* ================= avoidance map (route A) ================= */
const AL=DATA.map.alphabet,ALI={};for(let i=0;i<AL.length;i++)ALI[AL[i]]=i;
const MAP={dec:DATA.map.dec,rows:DATA.map.rows.map(r=>{
  const m0=r[0],s=r[1],n=s.length/3,az=new Float32Array(n),el=new Float32Array(n);
  for(let i=0;i<n;i++){const e=ALI[s[3*i+2]];
    if(e===AL.length-1){az[i]=NaN;el[i]=NaN;}else{az[i]=ALI[s[3*i]]*AL.length+ALI[s[3*i+1]]+DATA.map.azmin;el[i]=e+15;}}
  return {m0,n,az,el};})};
function rowFor(dec){let b=0,bd=1e9;for(let i=0;i<MAP.dec.length;i++){const d=Math.abs(MAP.dec[i]-dec);if(d<bd){bd=d;b=i;}}return b;}
function knot(R,k){const i=k-R.m0;if(i<0||i>=R.n)return null;const a=R.az[i];return a!==a?null:[a,R.el[i]];}
/* The controller for group B. dayc = {row, decNoon} for the day (looked up once per day). */
function dayContext(t){const tn=solarNoon(t),decNoon=sun(tn).dec,row=rowFor(decNoon);return {tn,decNoon,row};}
function ctrl(t,dc){
  const s=sun(t);dc=dc||dayContext(t);
  const m=4*s.ha,k=Math.floor(m),f=m-k,R=MAP.rows[dc.row],a=knot(R,k),b=knot(R,k+1);
  const out={s,mode:0,az:s.g,el:s.el,m,k,f,a,b,row:dc.row,decNoon:dc.decNoon};
  if(!a&&!b)return out;
  let pa=a,pb=b;
  if(!a){const q=sun(t-f*60000);pa=[q.g,q.el];}
  if(!b){const q=sun(t+(1-f)*60000);pb=[q.g,q.el];}
  out.mode=1;out.az=pa[0]+(pb[0]-pa[0])*f;out.el=pa[1]+(pb[1]-pa[1])*f;return out;
}

/* ================= panel geometry and clash test (as in LCP-Sim) ================= */
function axes(az,el){const a=az*D2R,e=Math.max(MINEL,el)*D2R,ce=Math.cos(e),se=Math.sin(e),sa=Math.sin(a),ca=Math.cos(a);
  const n=[ce*sa,ce*ca,se],r=Math.abs(se)>0.9999?[1,0,0]:[ca,-sa,0];
  return [r,[n[1]*r[2]-n[2]*r[1],n[2]*r[0]-n[0]*r[2],n[0]*r[1]-n[1]*r[0]],n];}
function sat(A,B,tx,ty,tz,e0,e1,e2){
  const E=[e0,e1,e2];
  const rad=(M,x,y,z)=>E[0]*Math.abs(M[0][0]*x+M[0][1]*y+M[0][2]*z)+E[1]*Math.abs(M[1][0]*x+M[1][1]*y+M[1][2]*z)+E[2]*Math.abs(M[2][0]*x+M[2][1]*y+M[2][2]*z);
  for(let w=0;w<2;w++)for(let i=0;i<3;i++){const a=(w?B:A)[i];
    if(Math.abs(tx*a[0]+ty*a[1]+tz*a[2])>rad(A,a[0],a[1],a[2])+rad(B,a[0],a[1],a[2]))return false;}
  for(let i=0;i<3;i++)for(let j=0;j<3;j++){
    let c0=A[i][1]*B[j][2]-A[i][2]*B[j][1],c1=A[i][2]*B[j][0]-A[i][0]*B[j][2],c2=A[i][0]*B[j][1]-A[i][1]*B[j][0];
    const nrm=Math.sqrt(c0*c0+c1*c1+c2*c2);if(nrm<=1e-6)continue;c0/=nrm;c1/=nrm;c2/=nrm;
    if(Math.abs(tx*c0+ty*c1+tz*c2)>rad(A,c0,c1,c2)+rad(B,c0,c1,c2))return false;}
  return true;
}
/* panel A at the origin pivot, panel B at pivot offset (vx,vy,vz); c = clearance in metres */
function clashPair(A,B,vx,vy,vz,c){const hw=W/2+c/2,ht=TH/2+c/2,off=PIV-TH/2;
  return sat(A,B,vx+off*(B[2][0]-A[2][0]),vy+off*(B[2][1]-A[2][1]),vz+off*(B[2][2]-A[2][2]),hw,hw,ht);}
function clash4(A,B,p,dz,c){return clashPair(A,B,p,0,dz,c)||clashPair(A,B,-p,0,dz,c)||clashPair(A,B,0,p,dz,c)||clashPair(A,B,0,-p,dz,c);}
/* largest clearance (m) kept between a panel and its four neighbours; -1 = boxes overlap */
function gap4(A,B,p,dz){if(clash4(A,B,p,dz,0))return -1;let lo=0,hi=0.6;if(!clash4(A,B,p,dz,hi))return hi;
  for(let i=0;i<11;i++){const mid=(lo+hi)/2;if(clash4(A,B,p,dz,mid))hi=mid;else lo=mid;}return lo;}
const offSun=(az,el,s)=>{const e=Math.max(MINEL,el)*D2R,q=s.el*D2R;return Math.acos(clamp(Math.sin(e)*Math.sin(q)+Math.cos(e)*Math.cos(q)*Math.cos((az-s.g)*D2R),-1,1))*R2D;};

/* ================= 3D view ================= */
function drawField(cv,V,panels,o){
  const [g,Wc,Hc]=setup(cv);
  const yw=V.yaw*D2R,tl=V.tilt*D2R,cy=Math.cos(yw),sy=Math.sin(yw),sp=Math.sin(tl),cp=Math.cos(tl);
  const ext=o.ext,top=o.top;
  const sc=Math.min(Wc/(2*ext*1.42+0.3),Hc/(2*ext*1.42*sp+top*cp+0.5));
  const cx=Wc/2,cy0=Hc/2+sc*top*cp/2;
  const P=(x,y,z)=>{const x1=x*cy-y*sy,y1=x*sy+y*cy;return [cx+sc*x1,cy0-sc*(y1*sp+z*cp),-y1*cp+z*sp];};
  const cam=[-sy*cp,-cy*cp,sp];
  const poly=(pts,fill,stroke)=>{g.beginPath();pts.forEach((q,i)=>i?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1]));g.closePath();if(fill){g.fillStyle=fill;g.fill();}if(stroke){g.strokeStyle=stroke;g.stroke();}};
  const ink=css('--ink'),rule=css('--rule');
  g.lineJoin='round';g.lineWidth=1;
  poly([P(-ext,-ext,0),P(ext,-ext,0),P(ext,ext,0),P(-ext,ext,0)],css('--ground'),rule);
  if(o.foot){g.setLineDash([5,4]);g.lineWidth=1.5;const f=o.foot;poly([P(-f,-f,0),P(f,-f,0),P(f,f,0),P(-f,f,0)],null,css('--soft'));g.setLineDash([]);g.lineWidth=1;
    const q=[P(-f,-f,0),P(f,-f,0),P(f,f,0),P(-f,f,0)].sort((u,v)=>v[1]-u[1])[0];g.fillStyle=css('--soft');g.font='12px system-ui,sans-serif';g.textAlign='center';g.textBaseline='top';g.fillText(o.footLabel||'',q[0],q[1]+5);}
  {const b=[-ext+0.5,-ext+0.5],dn=[Math.sin(-ROT*D2R),Math.cos(-ROT*D2R)],q=P(b[0],b[1],0),s=P(b[0]+0.9*dn[0],b[1]+0.9*dn[1],0);
   g.strokeStyle=ink;g.lineWidth=1.5;g.beginPath();g.moveTo(q[0],q[1]);g.lineTo(s[0],s[1]);g.stroke();g.fillStyle=ink;g.font='600 12px system-ui,sans-serif';g.textAlign='center';g.textBaseline='middle';
   const t=P(b[0]+1.25*dn[0],b[1]+1.25*dn[1],0);g.fillText('N',t[0],t[1]);g.lineWidth=1;}
  const items=[];
  panels.forEach((p,i)=>{const n=p.A[2],c=[p.x+(PIV-TH/2)*n[0],p.y+(PIV-TH/2)*n[1],p.z+(PIV-TH/2)*n[2]];p.c=c;
    items.push({k:0,p,d:P(p.x,p.y,p.z/2)[2]});items.push({k:1,p,d:P(c[0],c[1],c[2])[2]});});
  items.sort((u,v)=>u.d-v.d);
  const dot3=(u,v)=>u[0]*v[0]+u[1]*v[1]+u[2]*v[2];
  for(const it of items){const p=it.p;
    if(it.k===0){const b0=P(p.x,p.y,0),b1=P(p.x,p.y,H0),b2=P(p.x,p.y,p.z);
      g.strokeStyle=css('--post');g.lineWidth=3;g.beginPath();g.moveTo(b0[0],b0[1]);g.lineTo(b1[0],b1[1]);g.stroke();
      if(p.z>H0+1e-6){g.strokeStyle=css('--acc');g.lineWidth=5;g.beginPath();g.moveTo(b1[0],b1[1]);g.lineTo(b2[0],b2[1]);g.stroke();}
      g.lineWidth=1;
    }else{const c=p.c,[r,up,n]=p.A,hw=W/2,ht=TH/2,K=(sx,sy2,sz)=>P(c[0]+sx*hw*r[0]+sy2*hw*up[0]+sz*ht*n[0],c[1]+sx*hw*r[1]+sy2*hw*up[1]+sz*ht*n[1],c[2]+sx*hw*r[2]+sy2*hw*up[2]+sz*ht*n[2]);
      const cTop=p.bad?css('--clash'):p.grp?css('--b'):css('--a'),cSide=p.bad?css('--clash2'):p.grp?css('--b2'):css('--a2'),cBack=p.bad?css('--clash2'):css('--back');
      const neg=v=>[-v[0],-v[1],-v[2]];
      const faces=[[n,[K(-1,-1,1),K(1,-1,1),K(1,1,1),K(-1,1,1)],cTop,1],[neg(n),[K(-1,-1,-1),K(1,-1,-1),K(1,1,-1),K(-1,1,-1)],cBack,0],
        [r,[K(1,-1,-1),K(1,1,-1),K(1,1,1),K(1,-1,1)],cSide,0],[neg(r),[K(-1,-1,-1),K(-1,1,-1),K(-1,1,1),K(-1,-1,1)],cSide,0],
        [up,[K(-1,1,-1),K(1,1,-1),K(1,1,1),K(-1,1,1)],cSide,0],[neg(up),[K(-1,-1,-1),K(1,-1,-1),K(1,-1,1),K(-1,-1,1)],cSide,0]];
      for(const f of faces) if(dot3(f[0],cam)>0){poly(f[1],f[2],ink);
        if(p.bad&&f[3]){g.save();g.beginPath();f[1].forEach((q,i)=>i?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1]));g.closePath();g.clip();
          g.strokeStyle='rgba(255,255,255,.55)';g.lineWidth=1.5;const xs=f[1].map(q=>q[0]),ys=f[1].map(q=>q[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
          g.beginPath();for(let x=x0-(y1-y0);x<x1;x+=7){g.moveTo(x,y1);g.lineTo(x+(y1-y0),y0);}g.stroke();g.restore();g.lineWidth=1;}}
    }
  }
  if(o.sun&&o.sun.el>0){const e=o.sun.el*D2R,a=o.sun.g*D2R,s=[Math.cos(e)*Math.sin(a),Math.cos(e)*Math.cos(a),Math.sin(e)];
    const z0=o.sunBase||H0+0.9,p0=P(0,0,z0),p1=P(2.0*s[0],2.0*s[1],z0+2.0*s[2]);
    g.strokeStyle=css('--sun');g.lineWidth=2;g.setLineDash([3,3]);g.beginPath();g.moveTo(p0[0],p0[1]);g.lineTo(p1[0],p1[1]);g.stroke();g.setLineDash([]);
    g.fillStyle=css('--sun');g.beginPath();g.arc(p1[0],p1[1],8,0,7);g.fill();g.strokeStyle=css('--bg');g.stroke();g.lineWidth=1;}
}
function dragView(cv,V,redraw){let on=false,x0=0,y0=0;
  cv.addEventListener('pointerdown',e=>{on=true;x0=e.clientX;y0=e.clientY;cv.setPointerCapture(e.pointerId);cv.style.cursor='grabbing';});
  cv.addEventListener('pointermove',e=>{if(!on)return;V.yaw+=(e.clientX-x0)*0.4;V.tilt=clamp(V.tilt+(e.clientY-y0)*0.3,4,90);x0=e.clientX;y0=e.clientY;redraw();});
  const end=()=>{on=false;cv.style.cursor='grab';};cv.addEventListener('pointerup',end);cv.addEventListener('pointercancel',end);
}
/* field of n x n panels; pose(i,j) -> {az, el, grp}; lift for checkerboard */
function fieldPanels(n,p,lift,pose){const out=[];for(let j=0;j<n;j++)for(let i=0;i<n;i++){const q=pose(i,j);
  out.push({i,j,x:(i-(n-1)/2)*p,y:(j-(n-1)/2)*p,z:H0+lift*((i+j)%2),A:axes(q.az,q.el),grp:q.grp,bad:false});}
  for(let a=0;a<out.length;a++)for(let b=a+1;b<out.length;b++){const u=out[a],v=out[b],di=Math.abs(u.i-v.i),dj=Math.abs(u.j-v.j);
    if(di>1||dj>1)continue;if(clashPair(u.A,v.A,v.x-u.x,v.y-u.y,v.z-u.z,CLR)){u.bad=v.bad=true;}}
  return out;}

/* ================= time base ================= */
const SEASON0=2025;                                   // first season in the selector = 2025/26
const dayT0=(season,day)=>Date.UTC(SEASON0+season,9,1)+day*86400000-TZH*3600000;   // local midnight; day 0 = 1 Oct
const dateLabel=(season,day)=>{const x=new Date(Date.UTC(SEASON0+season,9,1)+day*86400000);return x.getUTCDate()+' '+MON[x.getUTCMonth()]+' '+x.getUTCFullYear();};
const localSec=t=>(((t+TZH*3600000)%86400000)+86400000)%86400000/1000;

/* ================= day scan (shared) ================= */
const MH=150,STEP=0.5;                                 // minutes around solar noon, step
function scanDay(tn,fn,mh,step){mh=mh||MH;step=step||STEP;const out=[];for(let m=-mh;m<=mh+1e-9;m+=step)out.push(fn(tn+m*60000,m));return out;}
/* clock ticks: whole half hours or hours of local time inside a window of +-mh minutes around solar noon */
function clockTicks(tn,mh,every){const out=[],l0=localSec(tn)/60;for(let c=Math.ceil((l0-mh)/every)*every;c<=l0+mh;c+=every)out.push([c-l0,hhmm(c*60)]);return out;}

/* ================= bench 1: the avoidance move ================= */
const B1={season:1,day:81,m:-18,mode:1,V:{yaw:-32,tilt:38},playing:false,raf:0,dc:null,scan:null,stats:null};
function b1Day(){
  const t12=dayT0(B1.season,B1.day)+12*3600000;B1.dc=dayContext(t12);const dc=B1.dc;
  B1.scan=scanDay(dc.tn,(t,m)=>{const c=ctrl(t,dc),A=axes(c.s.g,c.s.el),Bx=axes(c.az,c.el);
    const tt=c.s.el>50&&clash4(A,A,P0,0,CLR),gp=c.mode?gap4(A,Bx,P0,0):(tt?-2:9);
    return {m,t,g:c.s.g,el:c.s.el,az:c.az,elY:c.el,mode:c.mode,tt,gap:gp,off:c.mode&&offSun(c.az,c.el,c.s)>0.81};});
  const sc=B1.scan,cnt=f=>sc.filter(f).length*STEP;
  const av=sc.filter(r=>r.mode);
  B1.stats={tt:cnt(r=>r.tt),avoid:cnt(r=>r.mode),off:cnt(r=>r.off),gap:av.length?Math.min(...av.map(r=>r.gap)):null,
    m0:av.length?av[0].m:null,m1:av.length?av[av.length-1].m:null,elmin:av.length?Math.min(...av.map(r=>r.elY)):null,
    tt0:(sc.find(r=>r.tt)||{}).m,tt1:(sc.slice().reverse().find(r=>r.tt)||{}).m};
}
const b1T=()=>B1.dc.tn+B1.m*60000;
function b1State(){const t=b1T(),c=ctrl(t,B1.dc);const useAvoid=B1.mode===1;
  return {t,c,yaz:useAvoid?c.az:c.s.g,yel:useAvoid?c.el:c.s.el};}
function b1Draw(){
  const st=b1State(),c=st.c,s=c.s;
  const panels=fieldPanels(4,P0,0,(i,j)=>((i+j)%2)?{az:st.yaz,el:st.yel,grp:1}:{az:s.g,el:s.el,grp:0});
  drawField($('c1'),B1.V,panels,{ext:1.5*P0+1.25,top:H0+2.9,sun:s});
  const A=axes(s.g,s.el),Bx=axes(st.yaz,st.yel),gp=gap4(A,Bx,P0,0),bad=gp<CLR-1e-9;
  $('b1chip').className='chip'+(bad?' bad':'');
  $('b1chipT').textContent=bad?(gp<0?'Clash: panels overlap':'Too close: '+f1(gp*100)+' cm between neighbours'):'Clear: '+(gp>=0.6?'more than 60':f1(gp*100))+' cm between neighbours';
  $('b1clock').textContent=hhmmss(localSec(st.t))+' SAST';
  $('b1rel').textContent=Math.abs(B1.m)<0.05?'solar noon':f1(Math.abs(B1.m))+' min '+(B1.m<0?'before':'after')+' solar noon';
  $('oDay').textContent=dateLabel(B1.season,B1.day);$('oMin').textContent=hhmm(localSec(st.t));
  $('rSun').textContent=f1(s.el)+'° high, '+compass(s.az)+' ('+f1(s.az)+'°)';
  $('rA').textContent='az '+f1(s.az)+'°, el '+f1(s.el)+'°';
  const yTrue=((st.yaz+ROT)%360+360)%360;
  $('rB').textContent='az '+f1(yTrue)+'°, el '+f1(st.yel)+'°';
  const avoiding=B1.mode===1&&c.mode===1;
  $('rMode').textContent=B1.mode===0?'TRACK (avoidance switched off)':avoiding?'AVOID, '+f1(offSun(st.yaz,st.yel,s))+'° off the sun':'TRACK';
  $('rMode').className='val'+(avoiding?' avoid':'');
  b1Chart(st);b1Pose(st);b1Trace(st);
}
function b1Stats(){const q=B1.stats,tn=B1.dc.tn,lt=m=>hhmm(localSec(tn+m*60000));
  $('sTT').textContent=q.tt>0?Math.round(q.tt)+' min':'none';
  $('sTTw').textContent=q.tt>0?lt(q.tt0)+' to '+lt(q.tt1)+' SAST':'this day needs no avoidance';
  $('sAv').textContent=q.avoid>0?Math.round(q.off)+' min':'0 min';
  $('sAvw').textContent=q.avoid>0?lt(q.m0)+' to '+lt(q.m1)+', lowest elevation '+Math.round(q.elmin)+'°':'group B tracks all day';
  $('sGap').textContent=q.gap==null?'n/a':(q.gap>=0.6?'> 60':f1(q.gap*100))+' cm';
  $('sNoon').textContent=hhmmss(localSec(tn));$('sDec').textContent=f2(B1.dc.decNoon)+'°';
}
/* --- day chart: elevation and azimuth of both groups --- */
let b1Geo=null;
function b1Chart(st){
  const cv=$('c1d'),[g,Wc,Hc]=setup(cv),sc=B1.scan,L=46,R=14,Tp=8,strip=16,gapY=12,Bm=24;
  const ph=(Hc-Tp-Bm-strip-gapY*2)/2,x=m=>L+(m+MH)/(2*MH)*(Wc-L-R);
  const useAvoid=B1.mode===1;
  const elY=r=>useAvoid?r.elY:r.el,azY=r=>useAvoid?r.az:r.g;
  const lo1=Math.floor(Math.min(...sc.map(r=>Math.min(r.el,elY(r))))/10)*10,hi1=90;
  const allAz=sc.flatMap(r=>[r.g,azY(r)]),lo2=Math.floor(Math.min(...allAz)/30)*30,hi2=Math.ceil(Math.max(...allAz)/30)*30;
  const y1=v=>Tp+strip+gapY+ph-(v-lo1)/(hi1-lo1)*ph,y2=v=>Tp+strip+gapY*2+ph+ph-(v-lo2)/(hi2-lo2)*ph;
  b1Geo={L,R,Wc};
  const soft=css('--soft'),rule=css('--rule'),ink=css('--ink');
  g.font='12px system-ui,sans-serif';g.textBaseline='middle';
  // strip: clash without avoidance (red), group B avoiding (orange)
  const band=(f,col,yy,hh)=>{g.fillStyle=col;let s0=null;sc.forEach((r,i)=>{const on=f(r);if(on&&s0===null)s0=r.m;if((!on||i===sc.length-1)&&s0!==null){g.fillRect(x(s0),yy,Math.max(1.5,x(r.m)-x(s0)),hh);s0=null;}});};
  g.fillStyle=css('--panel');g.fillRect(L,Tp,Wc-L-R,strip);
  band(r=>r.tt,css('--clash'),Tp,strip/2-1);if(useAvoid)band(r=>r.mode,css('--b'),Tp+strip/2+1,strip/2-1);
  // grids
  g.strokeStyle=rule;g.lineWidth=1;g.fillStyle=soft;g.textAlign='right';
  for(let v=lo1;v<=hi1;v+=(hi1-lo1>50?20:10)){g.beginPath();g.moveTo(L,y1(v));g.lineTo(Wc-R,y1(v));g.stroke();g.fillText(v+'°',L-6,y1(v));}
  for(let v=lo2;v<=hi2;v+=(hi2-lo2>240?90:hi2-lo2>120?60:30)){g.beginPath();g.moveTo(L,y2(v));g.lineTo(Wc-R,y2(v));g.stroke();g.fillText(v+'°',L-6,y2(v));}
  g.textAlign='center';g.textBaseline='top';
  clockTicks(B1.dc.tn,MH,30).forEach(q=>{g.fillText(q[1],x(q[0]),Hc-Bm+6);g.beginPath();g.moveTo(x(q[0]),Hc-Bm);g.lineTo(x(q[0]),Hc-Bm+4);g.stroke();});
  const line=(fy,col,w)=>{g.strokeStyle=col;g.lineWidth=w;g.beginPath();sc.forEach((r,i)=>{const X=x(r.m),Y=fy(r);i?g.lineTo(X,Y):g.moveTo(X,Y);});g.stroke();};
  line(r=>y1(elY(r)),css('--b'),3.5);line(r=>y1(r.el),css('--a'),1.75);
  line(r=>y2(azY(r)),css('--b'),3.5);line(r=>y2(r.g),css('--a'),1.75);
  g.textAlign='left';g.textBaseline='top';g.font='600 12px system-ui,sans-serif';
  [['Elevation',y1(hi1)],['Azimuth, 0° = grid north, east positive',y2(hi2)]].forEach(q=>{const w=g.measureText(q[0]).width;g.fillStyle=css('--bg');g.globalAlpha=.85;g.fillRect(Wc-R-w-10,q[1]+1,w+8,17);g.globalAlpha=1;g.fillStyle=ink;g.fillText(q[0],Wc-R-w-6,q[1]+4);});
  // cursor
  const X=x(B1.m);g.strokeStyle=ink;g.lineWidth=1;g.beginPath();g.moveTo(X,Tp);g.lineTo(X,Hc-Bm);g.stroke();
  const dotAt=(Y,col)=>{g.fillStyle=col;g.beginPath();g.arc(X,Y,4.5,0,7);g.fill();g.strokeStyle=css('--bg');g.lineWidth=2;g.stroke();};
  dotAt(y1(st.c.s.el),css('--a'));dotAt(y1(st.yel),css('--b'));dotAt(y2(st.c.s.g),css('--a'));dotAt(y2(st.yaz),css('--b'));
}
/* --- pose map: where may a group B panel stand right now --- */
const PM={nx:181,ny:76,az0:-180,daz:2,img:null,key:''};
function b1Pose(st){
  const cv=$('c1p'),[g,Wc,Hc]=setup(cv),s=st.c.s,L=40,R=10,Tp=10,Bm=30;
  const azc=Math.round(s.g/2)*2,key=f2(s.g)+'|'+f2(s.el)+'|'+css('--unsafe');
  if(PM.key!==key){PM.key=key;const A=axes(s.g,s.el),off=document.createElement('canvas');off.width=PM.nx;off.height=PM.ny;
    const og=off.getContext('2d'),im=og.createImageData(PM.nx,PM.ny),c1=rgb(css('--unsafe')),c2=rgb(css('--clash'));
    for(let j=0;j<PM.ny;j++){const el=90-j;for(let i=0;i<PM.nx;i++){const az=PM.az0+i*PM.daz,Bx=axes(az,el),k=4*(j*PM.nx+i);
      if(clash4(A,Bx,P0,0,CLR)){const c=clash4(A,Bx,P0,0,0)?c2:c1;im.data[k]=c[0];im.data[k+1]=c[1];im.data[k+2]=c[2];im.data[k+3]=c===c2?150:255;}}}
    og.putImageData(im,0,0);PM.img=off;}
  const x=a=>L+(a-(-180))/360*(Wc-L-R),y=e=>Tp+(90-e)/75*(Hc-Tp-Bm);
  g.imageSmoothingEnabled=false;g.drawImage(PM.img,x(-181),y(90.5),x(181)-x(-181),y(14.5)-y(90.5));
  const soft=css('--soft'),rule=css('--rule'),ink=css('--ink');
  g.strokeStyle=rule;g.lineWidth=1;g.fillStyle=soft;g.font='12px system-ui,sans-serif';g.textAlign='right';g.textBaseline='middle';
  for(let e=15;e<=90;e+=15){g.beginPath();g.moveTo(L,y(e));g.lineTo(Wc-R,y(e));g.stroke();g.fillText(e+'°',L-6,y(e));}
  g.textAlign='center';g.textBaseline='top';
  [[-180,'S'],[-90,'W'],[0,'N'],[90,'E'],[180,'S']].forEach(q=>{g.beginPath();g.moveTo(x(q[0]),Tp);g.lineTo(x(q[0]),Hc-Bm);g.stroke();g.fillText(q[1],x(q[0]),Hc-Bm+5);});
  g.strokeStyle=ink;g.strokeRect(L,Tp,Wc-L-R,Hc-Tp-Bm);
  // paths of the day
  const sc=B1.scan,useAvoid=B1.mode===1;
  const path=(fa,fe,col)=>{g.strokeStyle=col;g.lineWidth=1.5;g.globalAlpha=.55;g.setLineDash([4,3]);g.beginPath();let pen=false,last=null;sc.forEach(r=>{const a=wrap180(fa(r)),X=x(a),Y=y(Math.max(15,fe(r)));
    if(pen&&last!==null&&Math.abs(a-last)<90)g.lineTo(X,Y);else g.moveTo(X,Y);pen=true;last=a;});g.stroke();g.setLineDash([]);g.globalAlpha=1;};
  path(r=>r.g,r=>r.el,css('--a'));if(useAvoid)path(r=>r.az,r=>r.elY,css('--b'));
  const mark=(a,e,col,ring)=>{const X=x(wrap180(a)),Y=y(Math.max(15,e));g.beginPath();g.arc(X,Y,6,0,7);g.fillStyle=col;g.fill();g.strokeStyle=css('--bg');g.lineWidth=2;g.stroke();if(ring){g.beginPath();g.arc(X,Y,9,0,7);g.strokeStyle=ink;g.lineWidth=1.5;g.stroke();}};
  mark(s.g,s.el,css('--a'),false);mark(st.yaz,st.yel,css('--b'),true);
}
function b1Trace(st){const c=st.c,u=new Date(st.t),R=MAP.rows[c.row];
  const kn=(q,k)=>q?('az '+f1(((q[0]+ROT)%360+360)%360)+'°, el '+q[1]+'°'):'TRACK (sun at that minute)';
  $('tUtc').textContent=u.toISOString().slice(0,19).replace('T',' ')+' UTC';
  $('tDec').textContent=f2(c.decNoon)+'°';
  $('tRow').textContent='row '+(c.row+1)+' of '+MAP.dec.length+', declination '+f2(MAP.dec[c.row])+'°'+(R.n?'':' (empty: no avoidance on this day)');
  $('tHa').textContent=f2(c.s.ha)+'° = '+f2(c.m)+' min from solar noon';
  $('tK0').textContent='minute '+c.k+': '+kn(c.a,c.k);$('tK1').textContent='minute '+(c.k+1)+': '+kn(c.b,c.k+1);
  $('tOut').textContent=c.mode?'AVOID: az '+f1(((c.az+ROT)%360+360)%360)+'°, el '+f1(c.el)+'°':'TRACK: az '+f1(c.s.az)+'°, el '+f1(c.s.el)+'° (the sun)';
}
function b1Sync(){$('day').value=B1.day;$('min').value=B1.m;$('season').value=B1.season;
  document.querySelectorAll('input[name=mode]').forEach(r=>{r.checked=+r.value===B1.mode;});}
function b1DayChanged(){b1Day();b1Stats();PM.key='';b1Draw();}
function b1Stop(){B1.playing=false;cancelAnimationFrame(B1.raf);$('play').setAttribute('aria-pressed','false');$('play').textContent='Play';}
function b1Play(){if(B1.playing){b1Stop();return;}
  const q=B1.stats,a=q.tt>0||q.avoid>0?Math.min(q.m0??q.tt0,q.tt0??q.m0)-12:-60,b=q.tt>0||q.avoid>0?Math.max(q.m1??q.tt1,q.tt1??q.m1)+12:60;
  if(B1.m<a||B1.m>=b-0.5)B1.m=a;B1.playing=true;$('play').setAttribute('aria-pressed','true');$('play').textContent='Pause';let last=performance.now();
  const step=now=>{if(!B1.playing)return;const dt=Math.min(0.1,(now-last)/1000);last=now;B1.m+=dt*4;if(B1.m>=b){B1.m=b;b1Stop();}$('min').value=B1.m;b1Draw();if(B1.playing)B1.raf=requestAnimationFrame(step);};
  B1.raf=requestAnimationFrame(step);}

/* ================= benches 2 and 3: wider spacing, checkerboard lift ================= */
function makeAlt(id,o){
  const S={m:-20,V:{yaw:-32,tilt:38},val:o.start,day:o.day,scan:null,playing:false,raf:0};
  const AH=270,AST=1;let tn=0;
  const dLabel=()=>{const x=new Date(Date.UTC(2026,7,1)+S.day*86400000);return x.getUTCDate()+' '+MON[x.getUTCMonth()];};
  const setDay=()=>{tn=solarNoon(Date.UTC(2026,7,1)+S.day*86400000+10*3600000);};setDay();
  const pitch=()=>o.kind==='pitch'?S.val:P0,lift=()=>o.kind==='lift'?S.val:0;
  function day(){S.scan=scanDay(tn,(t,m)=>{const s=sun(t),A=axes(s.g,s.el);return {m,tt:s.el>MINEL&&(clash4(A,A,pitch(),lift(),CLR))};},AH,AST);}
  function strip(){const cv=$(id+'s'),[g,Wc,Hc]=setup(cv),L=6,R=6,x=m=>L+(m+AH)/(2*AH)*(Wc-L-R);
    g.fillStyle=css('--panel');g.fillRect(L,4,Wc-L-R,14);g.fillStyle=css('--clash');let s0=null;
    S.scan.forEach((r,i)=>{if(r.tt&&s0===null)s0=r.m;if((!r.tt||i===S.scan.length-1)&&s0!==null){g.fillRect(x(s0),4,Math.max(1.5,x(r.m)-x(s0)),14);s0=null;}});
    g.strokeStyle=css('--ink');g.lineWidth=1.5;g.beginPath();g.moveTo(x(S.m),0);g.lineTo(x(S.m),22);g.stroke();
    g.fillStyle=css('--soft');g.font='12px system-ui,sans-serif';g.textBaseline='top';
    g.textAlign='center';clockTicks(tn,AH-20,60).forEach(q=>g.fillText(q[1],x(q[0]),24));}
  function curve(){const cv=$(id+'c'),[g,Wc,Hc]=setup(cv),d=o.curve,L=44,R=16,Tp=12,Bm=34;
    const x0=d[0][0],x1=d[d.length-1][0],dmax=Math.max(...d.map(q=>q[1])),ystep=dmax>200?100:dmax>80?50:25,ymax=Math.ceil(dmax/ystep)*ystep||ystep;
    const x=v=>L+(v-x0)/(x1-x0)*(Wc-L-R),y=v=>Tp+(1-v/ymax)*(Hc-Tp-Bm);
    g.font='12px system-ui,sans-serif';g.fillStyle=css('--soft');g.strokeStyle=css('--rule');g.lineWidth=1;g.textAlign='right';g.textBaseline='middle';
    for(let v=0;v<=ymax;v+=ystep){g.beginPath();g.moveTo(L,y(v));g.lineTo(Wc-R,y(v));g.stroke();g.fillText(v+' h',L-6,y(v));}
    g.textBaseline='top';o.ticks.forEach((v,i)=>{g.textAlign=i===o.ticks.length-1?'right':i?'center':'left';g.fillText(o.fmt(v),x(v)+(i===o.ticks.length-1?4:i?0:-4),Hc-Bm+6);});g.textAlign='center';
    g.fillText(o.xlabel,(L+Wc-R)/2,Hc-15);
    g.beginPath();d.forEach((q,i)=>i?g.lineTo(x(q[0]),y(q[1])):g.moveTo(x(q[0]),y(q[1])));g.lineTo(x(x1),y(0));g.lineTo(x(x0),y(0));g.closePath();g.globalAlpha=0.12;g.fillStyle=css('--clash');g.fill();g.globalAlpha=1;
    g.strokeStyle=css('--clash');g.lineWidth=2;g.beginPath();d.forEach((q,i)=>i?g.lineTo(x(q[0]),y(q[1])):g.moveTo(x(q[0]),y(q[1])));g.stroke();
    // marker for today and for the slider value
    const yr=year();const mk=(v,h,lab,fill)=>{g.beginPath();g.arc(x(v),y(h),5.5,0,7);g.fillStyle=fill;g.fill();g.strokeStyle=css('--bg');g.lineWidth=2;g.stroke();
      if(lab){g.fillStyle=css('--ink');g.font='600 12px system-ui,sans-serif';g.textAlign=x(v)>Wc*0.6?'right':'left';g.textBaseline='bottom';g.fillText(lab,x(v)+(x(v)>Wc*0.6?-9:9),Math.max(Tp+14,y(h)-6));}};
    g.strokeStyle=css('--ink');g.lineWidth=1;g.setLineDash([3,3]);g.beginPath();g.moveTo(x(S.val),Tp);g.lineTo(x(S.val),Hc-Bm);g.stroke();g.setLineDash([]);
    mk(S.val,yr[0],Math.round(yr[0])+' h a year',css('--ink'));
    S.geo={x0,x1,L,R,Wc,x,y};}
  function year(){const d=o.curve;let i=0;while(i<d.length-2&&d[i+1][0]<S.val)i++;const a=d[i],b=d[Math.min(i+1,d.length-1)],f=b[0]===a[0]?0:clamp((S.val-a[0])/(b[0]-a[0]),0,1);
    return [a[1]+(b[1]-a[1])*f,Math.round(a[2]+(b[2]-a[2])*f)];}
  function draw(){const t=tn+S.m*60000,s=sun(t),p=pitch();
    const panels=fieldPanels(4,p,lift(),()=>({az:s.g,el:s.el,grp:0}));
    drawField($(id),S.V,panels,{ext:1.5*Math.max(p,o.kind==='pitch'?2.3:P0)+1.25,top:H0+2.9+(o.kind==='lift'?1.0:0),sunBase:H0+0.9+(o.kind==='lift'?1.0:0),sun:s,foot:o.kind==='pitch'?1.5*P0+W/2:0,footLabel:'footprint today'});
    const bad=panels.some(q=>q.bad);$(id+'chip').className='chip'+(bad?' bad':'');
    $(id+'chipT').textContent=s.el<=0?'Sun is down':(bad?'Clash':'No clash')+' at '+hhmm(localSec(t))+', sun '+Math.round(s.el)+'° high';
    strip();}
  function all(){day();const mins=S.scan.filter(r=>r.tt).length*AST,yr=year();
    $(id+'val').textContent=o.fmt(S.val);$(id+'dayv').textContent=mins>0?Math.round(mins)+' min':'none';
    $(id+'dl').textContent=dLabel();$(id+'dl2').textContent=dLabel();
    $(id+'yr').textContent=yr[0]<0.05?'none':(yr[0]<10?f1(yr[0]):Math.round(yr[0]))+' h';$(id+'days').textContent=yr[0]<0.05?'0 days':yr[1]+' days';
    const today=o.curve[0][1],base=o.kind==='pitch'?P0:0;
    $(id+'need').textContent=yr[0]<0.05?'clash-free':Math.abs(S.val-base)<0.005?'as today':yr[0]>today+1?'worse than today':'still clashing';
    o.extra(S.val);
    // keep the view on a clash moment if there is one
    if(!S.userTime){const c=S.scan.filter(r=>r.tt);S.m=c.length?c[Math.floor(c.length/3)].m:-20;$(id+'t').value=S.m;}
    draw();curve();}
  $(id+'v').addEventListener('input',e=>{S.val=+e.target.value;all();});
  $(id+'d').addEventListener('input',e=>{S.day=+e.target.value;S.userTime=false;setDay();all();});
  $(id+'d').value=S.day;
  $(id+'t').addEventListener('input',e=>{S.m=+e.target.value;S.userTime=true;draw();});
  $(id+'play').addEventListener('click',()=>{if(S.playing){S.playing=false;cancelAnimationFrame(S.raf);$(id+'play').textContent='Play the day';return;}
    S.playing=true;S.userTime=true;$(id+'play').textContent='Pause';if(S.m>=AH-1)S.m=-AH;let last=performance.now();
    const step=now=>{if(!S.playing)return;const dt=Math.min(0.1,(now-last)/1000);last=now;S.m+=dt*18;if(S.m>=AH){S.m=AH;S.playing=false;$(id+'play').textContent='Play the day';}$(id+'t').value=S.m;draw();if(S.playing)S.raf=requestAnimationFrame(step);};
    S.raf=requestAnimationFrame(step);});
  dragView($(id),S.V,draw);
  return {S,all,draw,curve,year};
}

/* ================= static charts ================= */
const tip=$('tip');
function showTip(ev,html){tip.innerHTML=html;tip.hidden=false;const r=document.documentElement.getBoundingClientRect();let X=ev.clientX+14,Y=ev.clientY+14;const w=tip.offsetWidth,h=tip.offsetHeight;if(X+w>window.innerWidth-8)X=ev.clientX-w-14;if(Y+h>window.innerHeight-8)Y=ev.clientY-h-14;tip.style.left=X+'px';tip.style.top=Y+'px';}
const hideTip=()=>{tip.hidden=true;};
let seasonGeo=null;
function drawSeason(){
  const cv=$('cSeason'),[g,Wc,Hc]=setup(cv),d=DATA.season,n=d.dates.length,L=56,R=12,Tp=14,Bm=30;
  const ymax=Math.ceil(Math.max(...d.off,...d.tt)/30)*30,bw=(Wc-L-R)/n;
  const x=i=>L+i*bw,y=v=>Tp+(1-v/ymax)*(Hc-Tp-Bm);
  g.font='12px system-ui,sans-serif';g.fillStyle=css('--soft');g.strokeStyle=css('--rule');g.lineWidth=1;g.textAlign='right';g.textBaseline='middle';
  for(let v=0;v<=ymax;v+=30){g.beginPath();g.moveTo(L,y(v));g.lineTo(Wc-R,y(v));g.stroke();g.fillText(v+' min',L-6,y(v));}
  g.textAlign='left';g.textBaseline='top';
  d.dates.forEach((s,i)=>{if(s.slice(8)==='01'){g.beginPath();g.moveTo(x(i),Hc-Bm);g.lineTo(x(i),Hc-Bm+5);g.stroke();if(x(i)+30<Wc-R)g.fillText(MON[+s.slice(5,7)-1],x(i)+3,Hc-Bm+7);}});
  g.fillStyle=css('--b');d.off.forEach((v,i)=>{if(v>0){const h=y(0)-y(v);g.fillRect(x(i)+0.5,y(v),Math.max(1,bw-1),h);}});
  g.strokeStyle=css('--clash');g.lineWidth=2;g.beginPath();d.tt.forEach((v,i)=>{const X0=x(i),X1=x(i+1),Y=y(v);i?g.lineTo(X0,Y):g.moveTo(X0,Y);g.lineTo(X1,Y);});g.stroke();
  seasonGeo={L,bw,n};
}
function seasonHover(ev){const r=ev.currentTarget.getBoundingClientRect(),i=Math.floor((ev.clientX-r.left-seasonGeo.L)/seasonGeo.bw),d=DATA.season;
  if(i<0||i>=d.dates.length){hideTip();return;}const s=d.dates[i];
  showTip(ev,'<b>'+(+s.slice(8))+' '+MON[+s.slice(5,7)-1]+' '+s.slice(0,4)+'</b><br>Clash if all panels track: '+Math.round(d.tt[i])+' min<br>Group B off the sun: '+Math.round(d.off[i])+' min');}

/* ================= wiring ================= */
function fill(){document.querySelectorAll('[data-v]').forEach(e=>{const v=DATA.txt[e.dataset.v];e.textContent=v===undefined?'?':v;});
  const tb=$('motorRows');DATA.motor.forEach(r=>{const tr=document.createElement('tr');if(r.design)tr.className='pick';
    const pct=100*r.days/r.total;
    tr.innerHTML='<th scope="row">'+r.v+' °/min</th><td>'+r.plan+' °/min</td><td class="nw"><span class="meter"><i style="width:'+pct+'%"></i></span> '+r.days+' of '+r.total+'</td><td>'+(r.days===r.total?f1(r.off)+' h':'n/a')+'</td><td>'+(r.days===r.total?f2(r.loss)+' %':'n/a')+'</td>';
    tb.appendChild(tr);});
  const ab=$('axisRows');DATA.axes.forEach(r=>{const tr=document.createElement('tr');if(r.design)tr.className='pick';const ok=r.days===r.total&&r.off!=null;
    tr.innerHTML='<th scope="row">'+r.az+' °/min</th><td>'+r.el+' °/min</td><td class="nw"><span class="meter"><i style="width:'+100*r.days/r.total+'%"></i></span> '+r.days+' of '+r.total+'</td><td>'+(ok?f1(r.off)+' h':'n/a')+'</td><td>'+(ok?f2(r.loss)+' %':'n/a')+'</td>';ab.appendChild(tr);});
  const rb=$('routeRows');DATA.routes.forEach(r=>{const tr=document.createElement('tr');
    tr.innerHTML='<th scope="row">'+r.season+'</th><td>'+r.sun+'</td><td>'+r.A.days+' days, '+f1(r.A.off)+' h, '+f2(r.A.loss)+' %</td><td>'+r.A.fail+'</td><td>'+r.B.days+' days, '+f1(r.B.off)+' h, '+f2(r.B.loss)+' %</td><td>'+r.B.fail+'</td>';rb.appendChild(tr);});
}
let ALT1=null,ALT2=null;
function redrawAll(){cssCache={};PM.key='';b1Draw();drawSeason();ALT1.draw();ALT1.curve();ALT2.draw();ALT2.curve();}
function init(){
  fill();
  const sel=$('season');for(let i=0;i<6;i++){const o=document.createElement('option');o.value=i;o.textContent=(SEASON0+i)+'/'+String(SEASON0+i+1).slice(2);sel.appendChild(o);}
  b1Sync();b1Day();b1Stats();
  $('day').addEventListener('input',e=>{B1.day=+e.target.value;b1DayChanged();});
  $('season').addEventListener('change',e=>{B1.season=+e.target.value;b1DayChanged();});
  $('min').addEventListener('input',e=>{B1.m=+e.target.value;if(B1.playing)b1Stop();b1Draw();});
  document.querySelectorAll('input[name=mode]').forEach(r=>r.addEventListener('change',()=>{B1.mode=+r.value;b1Draw();}));
  $('play').addEventListener('click',b1Play);
  document.querySelectorAll('[data-day]').forEach(b=>b.addEventListener('click',()=>{b1Stop();B1.day=+b.dataset.day;b1Day();
    const q=B1.stats;B1.m=q.m0!=null?Math.round(q.m0+0.3*(q.m1-q.m0)):0;b1Sync();b1Stats();PM.key='';b1Draw();}));
  document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>{if(b.dataset.view==='top'){B1.V.yaw=0;B1.V.tilt=90;}else{B1.V.yaw=-32;B1.V.tilt=38;}b1Draw();}));
  dragView($('c1'),B1.V,b1Draw);
  const cd=$('c1d');let dragging=false;const setM=ev=>{const r=cd.getBoundingClientRect(),q=b1Geo;B1.m=clamp(((ev.clientX-r.left-q.L)/(q.Wc-q.L-q.R))*2*MH-MH,-MH,MH);$('min').value=B1.m;if(B1.playing)b1Stop();b1Draw();};
  cd.addEventListener('pointerdown',e=>{dragging=true;cd.setPointerCapture(e.pointerId);setM(e);});cd.addEventListener('pointermove',e=>{if(dragging)setM(e);});
  cd.addEventListener('pointerup',()=>{dragging=false;});cd.addEventListener('pointercancel',()=>{dragging=false;});
  ALT1=makeAlt('c2',{kind:'pitch',start:1.70,day:111,curve:DATA.pitch,ticks:[1.7,1.8,1.9,2.0,2.1,2.2,2.3],fmt:v=>v.toFixed(2)+' m',xlabel:'Distance between neighbouring pivots',
    extra:v=>{$('c2area').textContent='× '+f2((v/P0)**2);$('c2move').textContent=f2(1.5*(v-P0))+' m';}});
  ALT2=makeAlt('c3',{kind:'lift',start:0.30,day:80,curve:DATA.lift,ticks:[0,0.3,0.6,0.9,1.2,1.5],fmt:v=>v.toFixed(2)+' m',xlabel:'Lift of every second panel',
    extra:v=>{}});
  ALT1.all();ALT2.all();drawSeason();b1Draw();
  $('cSeason').addEventListener('pointermove',seasonHover);$('cSeason').addEventListener('pointerleave',hideTip);
  let rz=0;window.addEventListener('resize',()=>{clearTimeout(rz);rz=setTimeout(redrawAll,80);});
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change',redrawAll);
  new MutationObserver(redrawAll).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
  window.LCPAVOID={sun,ctrl,dayContext,solarNoon,axes,clashPair,clash4,gap4,MAP,B1,b1Draw,b1DayChanged,dayT0,scanDay};
}
init();
}
