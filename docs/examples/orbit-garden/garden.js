"use strict";
(() => {
  const defaults = {title:"Orbit Garden",subtitle:"A small universe, entirely yours.",palette:"tide",orbitCount:7,speed:0.65,seed:28};
  const config = {...defaults, ...(window.ORBIT_GARDEN || {})};
  const palettes = {
    tide:{colors:["#83edd4","#55b9e7","#e3d3a1","#9ab5f7"],label:"TIDAL MECHANISM"},
    ember:{colors:["#ffad84","#f2cc70","#ef7e92","#b6d9c0"],label:"EMBER ATLAS"},
    iris:{colors:["#c6b0ff","#f1aacb","#9cd7ef","#eed5a2"],label:"IRIDESCENT HOURS"}
  };
  const $ = id => document.getElementById(id);
  const canvas = $("scene"), ctx = canvas.getContext("2d", {alpha:false});
  if (!ctx) { $("subtitle").textContent = "This browser does not support Canvas 2D."; return; }
  let width=1,height=1,clock=0,last=0,frame=0,pending=0,yaw=-0.35,pitch=-0.49,zoom=1,drag=null;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let paused=reduced, spin=!reduced;
  $("title").textContent=config.title; $("subtitle").textContent=config.subtitle; document.title=config.title;
  $("palette").value=palettes[config.palette]?config.palette:"tide";
  $("speed").value=Math.max(0,Math.min(2,Number(config.speed)||0));
  $("count").value=Math.max(3,Math.min(10,Number(config.orbitCount)||7));
  $("spin").checked=spin;
  let seed=Number(config.seed)>>>0;
  const random=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
  const stars=Array.from({length:135},()=>({x:random(),y:random(),r:random()*.9+.2,a:random()*.23+.08}));
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  function point(x,y,z) {
    const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
    const rx=x*cy-z*sy, rz=x*sy+z*cy, ry=y*cp-rz*sp, depth=y*sp+rz*cp;
    const scale=Math.min(width*(width<600?.00105:.00069),height*.00112)*zoom;
    const perspective=950/(950+depth);
    return {x:width*(width<600?.5:.43)+rx*scale*perspective,y:height*.57+ry*scale*perspective,z:depth,s:scale*perspective};
  }
  function orbit(i,t) {
    const r=125+i*36, a=t+i*.49, tilt=.14+i*.15;
    const x=Math.cos(a)*r, z=Math.sin(a)*r;
    return {x,y:Math.sin(a*1.0)*r*Math.sin(tilt)*.48,z:z*Math.cos(tilt)+Math.sin(i*.8)*40};
  }
  function ring(i,color,alpha) {
    ctx.beginPath();
    for(let k=0;k<=160;k++) {const p=orbit(i,k/160*Math.PI*2),q=point(p.x,p.y,p.z);k?ctx.lineTo(q.x,q.y):ctx.moveTo(q.x,q.y);}
    ctx.strokeStyle=color;ctx.globalAlpha=alpha;ctx.lineWidth=i%2?1:1.3;ctx.stroke();ctx.globalAlpha=1;
  }
  function sphere(q,r,color) {
    const radius=Math.max(2,r*q.s);
    const halo=ctx.createRadialGradient(q.x,q.y,0,q.x,q.y,radius*4);
    halo.addColorStop(0,color+"38");halo.addColorStop(1,color+"00");
    ctx.fillStyle=halo;ctx.beginPath();ctx.arc(q.x,q.y,radius*4,0,Math.PI*2);ctx.fill();
    const g=ctx.createRadialGradient(q.x-radius*.35,q.y-radius*.4,radius*.08,q.x,q.y,radius);
    g.addColorStop(0,"#effff5");g.addColorStop(.22,color);g.addColorStop(1,"#142835");
    ctx.fillStyle=g;ctx.beginPath();ctx.arc(q.x,q.y,radius,0,Math.PI*2);ctx.fill();
  }
  function draw() {
    const palette=palettes[$("palette").value],count=Number($("count").value);
    const bg=ctx.createRadialGradient(width*.42,height*.55,10,width*.45,height*.55,width*.65);
    bg.addColorStop(0,"#172a3a");bg.addColorStop(.45,"#0d1824");bg.addColorStop(1,"#080e16");ctx.fillStyle=bg;ctx.fillRect(0,0,width,height);
    for(const s of stars){ctx.fillStyle=`rgba(190,219,233,${s.a})`;ctx.beginPath();ctx.arc(s.x*width,s.y*height,s.r,0,Math.PI*2);ctx.fill();}
    // A perspective grid provides depth; the scene is intentionally artistic.
    ctx.strokeStyle="#54788b";ctx.globalAlpha=.085;ctx.lineWidth=.7;
    for(let i=-5;i<=5;i++) {for(const side of [0,1]){const a=side?point(-550,165,i*100):point(i*100,165,-550),b=side?point(550,165,i*100):point(i*100,165,550);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();}}
    ctx.globalAlpha=1;
    if($("trails").checked) for(let i=0;i<count;i++) ring(i,palette.colors[i%4],.35);
    const bodies=[];
    for(let i=0;i<count;i++) {
      const p=orbit(i,clock*(.26/(1+i*.18))*(i%2?-1:1));
      bodies.push({q:point(p.x,p.y,p.z),r:12+(i%3)*4,color:palette.colors[i%4],i});
      for(let n=1;n<=12;n++) {const tail=orbit(i,clock*(.26/(1+i*.18))*(i%2?-1:1)-n*.025*(i%2?-1:1)),q=point(tail.x,tail.y,tail.z);ctx.globalAlpha=(1-n/13)*.24;ctx.fillStyle=palette.colors[i%4];ctx.beginPath();ctx.arc(q.x,q.y,Math.max(.7,2.6*q.s),0,Math.PI*2);ctx.fill();}
    }
    ctx.globalAlpha=1;bodies.push({q:point(0,0,0),r:29,color:palette.colors[2],i:-1});
    bodies.sort((a,b)=>b.q.z-a.q.z).forEach(b=>sphere(b.q,b.r,b.color));
    const c=point(0,0,0);ctx.strokeStyle=palette.colors[2];ctx.globalAlpha=.35;ctx.lineWidth=.7;
    ctx.beginPath();ctx.ellipse(c.x,c.y,58*c.s,14*c.s,-.35,0,Math.PI*2);ctx.stroke();ctx.globalAlpha=1;
    // Exposed read-only diagnostic marker for browser checks, not a completion claim.
    canvas.dataset.frames=String(++frame);canvas.dataset.ready="true";
  }
  function schedule() { if(!document.hidden&&!pending) pending=requestAnimationFrame(tick); }
  function tick(now) {
    pending=0;
    const dt=last?Math.min(.05,(now-last)/1000):0;last=now;
    if(!paused){clock+=dt*Number($("speed").value);if(spin&&!drag)yaw+=dt*.025;}
    draw();if(!paused&&!document.hidden)schedule();else last=0;
  }
  function refresh() {
    $("speed-value").textContent=Number($("speed").value).toFixed(2)+"×";
    $("count-value").textContent=$("count").value;$("orbit-stat").textContent=$("count").value.padStart(2,"0");
    $("scene-name").textContent=palettes[$("palette").value].label;
    document.documentElement.style.setProperty("--accent",palettes[$("palette").value].colors[0]);
    if(paused)draw();
  }
  function pauseLabel(){ $("pause").textContent=paused?"Resume":"Pause";$("pause").setAttribute("aria-pressed",String(paused)); }
  $("pause").addEventListener("click",()=>{paused=!paused;pauseLabel();if(!paused)schedule();});
  $("reset").addEventListener("click",()=>{yaw=-.35;pitch=-.49;zoom=1;clock=0;if(paused)draw();});
  for(const id of ["palette","speed","count","trails"])$(id).addEventListener("input",refresh);
  $("spin").addEventListener("change",()=>{spin=$("spin").checked;});
  canvas.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener("pointermove",e=>{if(!drag)return;yaw+=(e.clientX-drag.x)*.007;pitch=clamp(pitch+(e.clientY-drag.y)*.007,-1.3,1.3);drag={x:e.clientX,y:e.clientY};if(paused)draw();});
  for(const event of ["pointerup","pointercancel","lostpointercapture"])canvas.addEventListener(event,()=>{drag=null;});
  canvas.addEventListener("wheel",e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.55,1.8);if(paused)draw();},{passive:false});
  canvas.addEventListener("keydown",e=>{const delta={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,-.1],ArrowDown:[0,.1]}[e.key];if(delta){yaw+=delta[0];pitch=clamp(pitch+delta[1],-1.3,1.3);}else if(e.key==="+"||e.key==="=")zoom=clamp(zoom+.1,.55,1.8);else if(e.key==="-")zoom=clamp(zoom-.1,.55,1.8);else return;e.preventDefault();if(paused)draw();});
  function resize(){const rect=canvas.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);width=rect.width;height=rect.height;canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);draw();}
  new ResizeObserver(resize).observe(canvas);
  document.addEventListener("visibilitychange",()=>{last=0;if(!document.hidden&&!paused)schedule();});
  pauseLabel();resize();refresh();if(!paused)schedule();
})();
