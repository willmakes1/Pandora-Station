import * as THREE from 'three';
import { GLTFLoader } from './vendor/loaders/GLTFLoader.js';
import { OrbitControls } from './vendor/controls/OrbitControls.js';
import { SecondaryMotion } from './secondary_motion.js';
import { PoseTransition } from './pose_transition.js';
import { ExpressionLayer } from './expression_layer.js';
let expressions=null;

let bridge = null, readyEvent = null;
function report(event) { if (bridge) bridge.report(JSON.stringify(event)); else if(event.type==='ready') readyEvent=event; }
if (window.qt && window.QWebChannel) new QWebChannel(qt.webChannelTransport, channel => {
  bridge=channel.objects.bridge; if(readyEvent) report(readyEvent);
});
window.addEventListener('error', event => report({type:'error',message:event.message}));

const stageParameters=new URLSearchParams(window.location?.search??'');
const overlayMode=stageParameters.get('overlay')==='1';
document.documentElement?.classList.toggle('overlay',overlayMode);
const scene = new THREE.Scene();
scene.background=overlayMode?null:new THREE.Color('#10151e');
scene.fog=overlayMode?null:new THREE.Fog('#10151e',7,19);
const camera=overlayMode?new THREE.OrthographicCamera(-1,1,1,-1,.05,100):new THREE.PerspectiveCamera(32,1,.05,100);
camera.position.set(0,1.25,3.9);
const renderer = new THREE.WebGLRenderer({antialias:true,alpha:overlayMode,powerPreference:'low-power'});
if(overlayMode)renderer.setClearColor(0x000000,0);
renderer.setPixelRatio(1); renderer.outputColorSpace=THREE.SRGBColorSpace;
renderer.toneMapping=THREE.ACESFilmicToneMapping; renderer.toneMappingExposure=1.05;
document.body.appendChild(renderer.domElement);
const controls=overlayMode?null:new OrbitControls(camera,renderer.domElement);
if(controls){
  controls.target.set(0,.95,0);controls.enableDamping=true;
  controls.minDistance=1.8;controls.maxDistance=8;controls.maxPolarAngle=Math.PI*.52;controls.update();
}
scene.add(new THREE.HemisphereLight('#d6e6ff','#655064',1.5));
const key=new THREE.DirectionalLight('#fff2e5',2.4);key.position.set(-3,5,4);scene.add(key);
const rim=new THREE.DirectionalLight('#6ce4df',1.5);rim.position.set(3,3,-3);scene.add(rim);
const fill=new THREE.DirectionalLight('#db7db3',.65);fill.position.set(-3,1,-2);scene.add(fill);
const group=new THREE.Group();scene.add(group);
if(!overlayMode){
  const ground=new THREE.Mesh(new THREE.CircleGeometry(6,64),new THREE.MeshStandardMaterial({color:'#171e2a',roughness:.92}));
  ground.rotation.x=-Math.PI/2;ground.position.y=-.003;scene.add(ground);
  const ring=new THREE.Mesh(new THREE.RingGeometry(1.5,1.509,96),new THREE.MeshBasicMaterial({color:'#33565c',side:THREE.DoubleSide}));
  ring.rotation.x=-Math.PI/2;ring.position.y=-.002;scene.add(ring);
  // A small floor shadow grounds the heels without a second skinned render pass.
  const shadowPixels=new Uint8Array(64*64*4);
  for(let y=0;y<64;y++)for(let x=0;x<64;x++){
    const radius=Math.hypot((x-31.5)/31.5,(y-31.5)/31.5);
    shadowPixels[(y*64+x)*4+3]=Math.round(255*Math.pow(Math.max(0,1-radius),1.6));
  }
  const shadowTexture=new THREE.DataTexture(shadowPixels,64,64,THREE.RGBAFormat);
  shadowTexture.minFilter=THREE.LinearFilter;shadowTexture.magFilter=THREE.LinearFilter;shadowTexture.needsUpdate=true;
  const contactShadow=new THREE.Mesh(new THREE.PlaneGeometry(.58,.64),
    new THREE.MeshBasicMaterial({map:shadowTexture,transparent:true,opacity:.48,depthWrite:false}));
  contactShadow.rotation.x=-Math.PI/2;contactShadow.position.y=-.001;group.add(contactShadow);
}
let model,mixer,currentAction,clips={},active=true,speaking=false,actionUntil=0,moving=null,state={};
let lastFrame=performance.now(),elapsed=0,faceMeshes=[],jaw=null,jawPose=null;
let frames=0,frameWindow=performance.now(),fps=0;
let secondary=null,physicsStrength=.55,heading=0,locomotionScale=1;
let poseTransition=null;
let textureStatus={expected:0,loaded:0,missing:[]};
let sourceHeight=0;
let groundingCorrection=0,initialFloorY=0;
let modelHeightM=1.8,overlayFraming=null,readyToReport=false,renderedReady=false;
let viewName="front",viewTransition=null,actionFacing=null,returnToFront=false,actionTurn=null;
let desktopMotion={walking:false,preparing:false,facing:0,speed:0,clip:'walk',motionId:null,
  distanceMeters:null,totalDistanceMeters:null},pendingDesktopCommand=null,desktopSettleUntil=0;
let desktopPhaseOffset=0,desktopArrivalHeading=0;
let desktopTurnPending=false;
const defaultOutfit='modern';
let avatarFamily='legacy-v1';
let outfit=defaultOutfit,outfitNodes=[],availableOutfits=[],wardrobe=null,pendingWardrobeCommand=null;
let lastOutfitSwap=null;
const outfitIds=['storybook','modern','designed','signature','office','harlequin','beach'];
const currentOutfitIds=['storybook','modern','designed'];
let paletteMaterials=new Map();
function wardrobeParts(value){
  if(typeof value==='string'){
    const parts=value.split(':');if(parts.length===1)parts.push(parts[0]);
    return parts.length===2&&parts.every(p=>outfitIds.includes(p))?{top:parts[0],bottom:parts[1]}:null;
  }
  return value&&typeof value==='object'&&!Array.isArray(value)&&Object.keys(value).sort().join(',')==='bottom,top'
    &&outfitIds.includes(value.top)&&outfitIds.includes(value.bottom)?{top:value.top,bottom:value.bottom}:null;
}
function wardrobeToken(value){const p=wardrobeParts(value);return p?(p.top===p.bottom?p.top:p.top+':'+p.bottom):null;}
function wardrobeAvailable(value){
  const p=wardrobeParts(value);if(!p)return false;
  if(p.top===p.bottom&&!outfitNodes.some(n=>n.userData.outfit===p.top&&n.userData.clothingSlot))return availableOutfits.includes(p.top);
  return ['top','bottom'].every(piece=>outfitNodes.some(n=>n.userData.outfit===p[piece]&&n.userData.clothingSlot===piece));
}
function paletteSnapshot(original=false){
  const result={};
  for(const [key,entries] of paletteMaterials){
    const [name,piece,slot]=key.split(':');
    ((result[name]??={})[piece]??={})[slot]='#'+(original?entries[0].original:entries[0].material.color).getHexString();
  }
  return result;
}
function initializePalettes(){
  paletteMaterials=new Map();const clones=new Map();
  model.traverse(mesh=>{
    if(!mesh.isMesh)return;
    let owner=mesh;
    while(owner&&(!outfitIds.includes(owner.userData?.outfit)||!['top','bottom'].includes(owner.userData?.clothingSlot)))owner=owner.parent;
    if(!owner)return;
    const {outfit:name,clothingSlot:piece,pandoraColorSlots:mapping}=owner.userData;
    if(!mapping||typeof mapping!=='object')return;
    const originals=Array.isArray(mesh.material)?mesh.material:[mesh.material];
    const materials=originals.map(original=>{
      const slot=mapping[original?.name];if(!['primary','secondary'].includes(slot)||!original?.color)return original;
      const id=name+':'+piece+':'+original.uuid;
      let material=clones.get(id);
      if(!material){
        material=original.clone();clones.set(id,material);
        const key=name+':'+piece+':'+slot;
        if(!paletteMaterials.has(key))paletteMaterials.set(key,[]);
        paletteMaterials.get(key).push({material,original:original.color.clone()});
      }
      return material;
    });
    mesh.material=Array.isArray(mesh.material)?materials:materials[0];
  });
}
function setPalette(value){
  if(!value||typeof value!=='object'||Array.isArray(value)||!outfitIds.includes(value.outfit)||!['top','bottom'].includes(value.piece))return false;
  const keys=Object.keys(value),reset=Object.hasOwn(value,'reset'),slots=['primary','secondary'].filter(k=>Object.hasOwn(value,k));
  if(reset){if(value.reset!==true||keys.sort().join(',')!=='outfit,piece,reset')return false;}
  else if(!slots.length||keys.some(k=>!['outfit','piece','primary','secondary'].includes(k))||slots.some(k=>typeof value[k]!=='string'||!/^#[0-9a-fA-F]{6}$/.test(value[k])))return false;
  const selected=(reset?['primary','secondary']:slots).map(slot=>({slot,entries:paletteMaterials.get(value.outfit+':'+value.piece+':'+slot)}));
  if(reset?!selected.some(x=>x.entries):selected.some(x=>!x.entries))return false;
  for(const {slot,entries} of selected)for(const entry of entries??[])reset?entry.material.color.copy(entry.original):entry.material.color.set(value[slot]);
  report({type:'palette',palettes:paletteSnapshot(),defaults:paletteSnapshot(true)});return true;
}
const locomotionSpeed={walk:.48,playful_strut:.34};
const locomotionStopPhase={walk:0,playful_strut:0};
const easeTravel=t=>t*t*t*(t*(6*t-15)+10);

function gaitCycle(name){return Number.isFinite(clips[name]?.duration)&&clips[name].duration>0?clips[name].duration:(name==='walk'?1.2:1.6);}
function gaitOffset(name,distance){
  const cycle=gaitCycle(name),travelSeconds=distance/(locomotionSpeed[name]*locomotionScale);
  // End at the authored double-support phase. The starting pose blends from idle.
  return ((locomotionStopPhase[name]*cycle-travelSeconds)%cycle+cycle)%cycle;
}
function syncGaitPhase(action,name,distance,offset=0){
  action.setEffectiveTimeScale(0);
  action.time=(offset+Math.max(0,distance)/(locomotionSpeed[name]*locomotionScale))%gaitCycle(name);
}
function travelProfile(distance,nominal,requested){
  const minimum=nominal*.65,maximum=Math.min(2,nominal*1.25),ramp=.35;
  let speed=distance/(Math.max(.001,requested)-Math.min(ramp,Math.max(.001,requested)/2));
  speed=THREE.MathUtils.clamp(speed,minimum,maximum);
  const durationFor=value=>distance/value+Math.min(ramp,distance/value);
  const low=Math.max(1,Math.ceil(durationFor(maximum)*1000));
  const high=Math.max(low,Math.floor(durationFor(minimum)*1000));
  const duration=THREE.MathUtils.clamp(Math.round(durationFor(speed)*1000),low,high)/1000;
  const rampSeconds=Math.min(ramp,duration/2);
  return {distance,duration,ramp:rampSeconds,speed:distance/(duration-rampSeconds)};
}
function travelSample(profile,seconds){
  const {distance,duration,ramp,speed}=profile;
  if(seconds<=0)return {distance:0,speed:0};
  if(seconds>=duration)return {distance,speed:0};
  if(seconds<ramp){const phase=Math.PI*seconds/ramp;return {
    distance:.5*speed*(seconds-ramp/Math.PI*Math.sin(phase)),speed:.5*speed*(1-Math.cos(phase))};}
  if(seconds<=duration-ramp)return {distance:speed*(seconds-ramp/2),speed};
  const remaining=duration-seconds,phase=Math.PI*remaining/ramp;
  return {distance:distance-.5*speed*(remaining-ramp/Math.PI*Math.sin(phase)),speed:.5*speed*(1-Math.cos(phase))};
}

function play(name,blend=.4,speed=1) {
  if(!mixer || !clips[name]) return false;
  const action=mixer.clipAction(clips[name]);
  if(action===currentAction){action.setEffectiveTimeScale(speed);return true;}
  secondary?.restore();
  if(currentAction)poseTransition?.begin(blend,currentAction.getClip?.().name??currentAction.clipName,name);
  const wasBackFacing=actionFacing!==null;
  actionFacing=null;
  if(actionFacing!==null){returnToFront=false;desktopTurnPending=false;beginActionTurn(actionFacing);}
  else if(wasBackFacing){
    returnToFront=true;beginActionTurn(0);
    if(overlayMode&&!desktopMotion.walking)desktopMotion.facing=0;
  }
  if(poseTransition){const previousTime=currentAction?.time;mixer.stopAllAction();if(currentAction)currentAction.time=previousTime;}
  action.reset().setEffectiveTimeScale(speed).setEffectiveWeight(1).setLoop(THREE.LoopRepeat,Infinity).play();
  if(currentAction&&!poseTransition) currentAction.crossFadeTo(action,blend,false);
  currentAction=action; return true;
}
function beginActionTurn(target,duration=.65){
  const turn=Math.atan2(Math.sin(target-group.rotation.y),Math.cos(target-group.rotation.y));
  actionTurn={from:group.rotation.y,to:group.rotation.y+turn,start:elapsed,duration};
}
function command(command,internal=false) {
  if(!model) return;
  // Saved presentation requests from older installs must settle safely.
  if(command?.clip==='twerk')command={...command,clip:'idle'};
  if(command?.expression)expressions?.set(command.expression,command.duration??4,command.blend??.4);
  else if(command?.clip==='idle')expressions?.set(null);
  if(command?.expression&&!command.clip)return;
  if(command?.palette){setPalette(command.palette);return;}
  if(command?.wardrobe){setOutfit({outfit:wardrobeToken(command.wardrobe),transition:true});return;}
  if(command?.outfit){setOutfit({outfit:command.outfit,transition:true});return;}
  if(wardrobe&&!internal){pendingWardrobeCommand={...command};return;}
  // Native entrance owns the gait until the window arrives; keep the latest
  // requested gesture for immediately after its brief front-facing settle.
  if(overlayMode&&(desktopMotion.walking||desktopMotion.preparing)){pendingDesktopCommand={...command};return;}
  pendingDesktopCommand=null;
  if(!overlayMode&&command.clip in locomotionSpeed&&('x' in command||'z' in command)){
    if(!clips[command.clip]){report({type:'error',message:'Animation missing: '+command.clip});return;}
    const target=new THREE.Vector3(command.x??group.position.x,0,command.z??group.position.z);
    const delta=target.clone().sub(group.position);
    const distance=delta.length();
    if(distance<.001){moving=null;actionUntil=0;play(speaking?'talk':'idle',.3);return;}
    heading=Math.atan2(delta.x,delta.z);
    const turn=Math.atan2(Math.sin(heading-group.rotation.y),Math.cos(heading-group.rotation.y));
    const alignDuration=Math.max(.25,.18+.47*Math.abs(turn)/Math.PI);
    const profile=travelProfile(distance,locomotionSpeed[command.clip]*locomotionScale,command.duration);
    play(speaking?'talk':'idle',.2);
    moving={from:group.position.clone(),target,start:elapsed+alignDuration,duration:profile.duration,
      clip:command.clip,alignFrom:group.rotation.y,turn,alignDuration,alignStart:elapsed,
      profile,distance,phaseOffset:gaitOffset(command.clip,distance)};
    // Align from an idle pose before translation. Distance sets the actual gait
    // phase; short requests are lengthened instead of accelerating the walk.
    actionUntil=moving.start+moving.duration;returnToFront=false;actionFacing=null;actionTurn=null;
  }else{
    const repeatCommand=currentAction?.getClip?.().name===command.clip;
    if(!play(command.clip,command.blend,command.speed)){report({type:'error',message:'Animation missing: '+command.clip});return;}
    if(repeatCommand&&command.clip!=='idle')currentAction.reset().play();
    if(command.loop===false&&command.clip!=='idle'){currentAction.setLoop(THREE.LoopOnce,1);currentAction.clampWhenFinished=true;}
    else {currentAction.setLoop(THREE.LoopRepeat,Infinity);currentAction.clampWhenFinished=false;}
    actionUntil=command.clip==='idle'?0:elapsed+command.duration;
    moving=null;heading=group.rotation.y;
  }
  report({type:'action',message:command.clip.replaceAll('_',' ')});
}
function applyOutfit(name){
  if(!wardrobeAvailable(name))return false;
  if(wardrobe?.phase==='leaving'){
    group.updateMatrixWorld(true);
    model.traverse(mesh=>{if(mesh.isSkinnedMesh){mesh.skeleton.update();mesh.computeBoundingBox();}});
    const box=new THREE.Box3().setFromObject(model),xs=[];
    for(const x of [box.min.x,box.max.x])for(const y of [box.min.y,box.max.y])for(const z of [box.min.z,box.max.z])xs.push(new THREE.Vector3(x,y,z).project(camera).x);
    lastOutfitSwap={outfit:name,minimumScreenX:Math.min(...xs),maximumScreenX:Math.max(...xs),elapsed};
  }
  const selected=wardrobeParts(name);
  for(const node of outfitNodes)node.visible=node.userData.outfit===(selected?.[node.userData.clothingSlot]??name);
  outfit=name;report({type:'outfit',outfit,transition:!!wardrobe});return true;
}
function setOutfit(value={}){
  if(typeof value!=='string'&&(!value||typeof value!=='object'||Array.isArray(value)||Object.keys(value).some(key=>!['outfit','transition'].includes(key))
    ||('transition' in value&&typeof value.transition!=='boolean')))return false;
  const name=typeof value==='string'?value:value.outfit;
  if(!model||!wardrobeAvailable(name))return false;
  if(value.transition===false)return applyOutfit(name);
  if(overlayMode){report({type:'outfit_request',outfit:name});return true;}
  if(wardrobe){if(wardrobe.phase==='leaving')wardrobe.outfit=name;else wardrobe.queued=name;return true;}
  if(name===outfit)return true;
  camera.updateMatrixWorld(true);
  const right=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0);right.y=0;right.normalize();
  const origin=group.position.clone();
  const cameraRight=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0);
  const cameraForward=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,2).negate();
  const relative=origin.clone().sub(camera.position),depth=Math.max(.5,relative.dot(cameraForward));
  const halfWidth=Math.tan(THREE.MathUtils.degToRad(camera.fov/2))*depth*camera.aspect;
  const distance=Math.max(.8,halfWidth-relative.dot(cameraRight)+modelHeightM*.55);
  const exit=origin.clone().addScaledVector(right,distance);
  wardrobe={outfit:name,origin,phase:'leaving'};pendingWardrobeCommand=null;
  command({clip:'walk',x:exit.x,z:exit.z,duration:distance/(locomotionSpeed.walk*locomotionScale),blend:.5,speed:1},true);
  return true;
}
function setDesktopMotion(value={}){
  if(!overlayMode)return false;
  const previous=desktopMotion;
  const clip=value.clip in locomotionSpeed?value.clip:'walk';
  const distance=Number.isFinite(value.distanceMeters)?THREE.MathUtils.clamp(value.distanceMeters,0,1000):null;
  const totalDistance=Number.isFinite(value.totalDistanceMeters)?THREE.MathUtils.clamp(value.totalDistanceMeters,0,1000):null;
  desktopMotion={walking:!!value.walking,preparing:!!value.preparing,clip,
    motionId:Number.isSafeInteger(value.motionId)?value.motionId:null,
    distanceMeters:distance,totalDistanceMeters:totalDistance,
    facing:[-1,0,1].includes(value.facing)?value.facing:0,
    speed:Number.isFinite(value.speed)?THREE.MathUtils.clamp(value.speed,0,Math.min(2,locomotionSpeed[clip]*locomotionScale*1.25)):0};
  const newJourney=desktopMotion.motionId!==previous.motionId||clip!==previous.clip||(!previous.walking&&!previous.preparing);
  if(newJourney)desktopPhaseOffset=totalDistance===null?0:gaitOffset(clip,totalDistance);
  moving=null;group.position.set(0,0,0);
  if(desktopMotion.preparing){
    desktopTurnPending=false;
    actionUntil=0;play(speaking?'talk':'idle',.3);returnToFront=false;
    if(value.snapFacing){group.rotation.y=desktopMotion.facing*Math.PI/2;actionTurn=null;}
    else beginActionTurn(desktopMotion.facing*Math.PI/2,.4);
  }else if(desktopMotion.walking){
    desktopTurnPending=false;
    actionUntil=0;
    play(clip,.25,distance===null?desktopMotion.speed/(locomotionSpeed[clip]*locomotionScale):0);
    if(distance!==null)syncGaitPhase(currentAction,clip,distance,desktopPhaseOffset);
    returnToFront=false;actionTurn=null;
  }else if(previous.walking||previous.preparing){
    if(previous.walking&&distance!==null&&currentAction)syncGaitPhase(currentAction,previous.clip,distance,desktopPhaseOffset);
    actionUntil=0;desktopSettleUntil=elapsed+.45;desktopArrivalHeading=group.rotation.y;desktopTurnPending=true;
    play(speaking?'talk':'idle',.35);
    if(poseTransition?.active?.closing)desktopSettleUntil=elapsed+poseTransition.active.duration+.05;
  }
  return true;
}
function setView(name){
  if(overlayMode||!['front','side','rear-three-quarter'].includes(name))return false;
  viewName=name;
  viewTransition={from:camera.position.clone(),fromTarget:controls.target.clone(),start:elapsed,duration:.6,
    to:name==='front'?new THREE.Vector3(0,1.25,3.9):name==='side'?new THREE.Vector3(3.9,1.25,0):new THREE.Vector3(2.7,1.3,-3.1),
    toTarget:new THREE.Vector3(0,.95,0)};
  viewTransition.fromOrbit=new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
  viewTransition.toOrbit=new THREE.Spherical().setFromVector3(viewTransition.to.clone().sub(viewTransition.toTarget));
  const angle=viewTransition.toOrbit.theta-viewTransition.fromOrbit.theta;
  viewTransition.toOrbit.theta=viewTransition.fromOrbit.theta+Math.atan2(Math.sin(angle),Math.cos(angle));
  controls.enabled=false;controls.enableDamping=false;
  return true;
}
window.pandoraAvatar={command,setDesktopMotion,setView,setOutfit,setPalette,setState:value=>{state=value;},setSpeaking:value=>{speaking=!!value;},
  setPhysics:value=>{physicsStrength=Number.isFinite(value)?THREE.MathUtils.clamp(value,0,1):.55;secondary?.setStrength(physicsStrength);},
  setActive:value=>{active=!!value;lastFrame=performance.now();secondary?.reset();},
  measureFloor:()=>{
    if(!model)return null;
    group.updateMatrixWorld(true);
    model.traverse(mesh=>{if(mesh.isSkinnedMesh)mesh.computeBoundingBox();});
    return new THREE.Box3().setFromObject(model).min.y;
  },
  inspect:()=>{const gl=renderer.getContext(),extension=gl.getExtension('WEBGL_debug_renderer_info');
    return {ready:renderedReady,isOverlay:overlayMode,view:viewName,avatarFamily,outfit,wardrobe:wardrobeParts(outfit),palettes:paletteSnapshot(),defaults:paletteSnapshot(true),availableOutfits:[...availableOutfits],outfitTransition:wardrobe?.phase??null,lastOutfitSwap,outfitVisibility:Object.fromEntries(availableOutfits.map(name=>[name,{total:outfitNodes.filter(n=>n.userData.outfit===name).length,visible:outfitNodes.filter(n=>n.userData.outfit===name&&n.visible).length}])),poseTransition:poseTransition?.inspect(),actionFacing:actionFacing===null?"default":"back",facingRadians:group.rotation.y,overlayFraming,desktopMotion:{...desktopMotion},gait:{clip:currentAction?.getClip?.().name,time:currentAction?.time??0,phaseLocked:desktopMotion.distanceMeters!==null&&desktopMotion.walking},clips:Object.keys(clips),position:group.position.toArray(),active,speaking,fps,physics:secondary?.inspect(),textures:textureStatus,sourceHeight,scale:locomotionScale,groundingCorrection,initialFloorY,
     renderer:gl.getParameter(extension?extension.UNMASKED_RENDERER_WEBGL:gl.RENDERER)};}};

new GLTFLoader().load('../model/harley.glb',async gltf=>{
  model=gltf.scene;
  let storybookBody=false;model.traverse(n=>{if(['storybook','modern'].includes(n.userData?.outfit))storybookBody=true;});
  avatarFamily=gltf.parser?.json?.asset?.extras?.avatarFamily||(storybookBody?'storybook-v1':'legacy-v1');
  try {
    const response=await fetch('../wardrobe/manifest.json',{cache:'no-store'});
    if(response.ok){
      const manifest=await response.json();
      if((manifest.avatar_family||'legacy-v1')!==avatarFamily)throw new Error('Garment belongs to a different avatar body; refit and reinstall it.');
      if(!/^[a-f0-9]{64}\.glb$/.test(manifest.file))throw new Error('Invalid wardrobe revision');
      const garment=await new GLTFLoader().loadAsync('../wardrobe/'+manifest.file);
      const bones=new Map(); model.traverse(n=>{if(n.isBone)bones.set(n.name,n);});
      model.updateMatrixWorld(true); garment.scene.updateMatrixWorld(true);
      const meshes=[];garment.scene.traverse(n=>{if(n.isMesh)meshes.push(n);});
      for(const mesh of meshes)if(!mesh.isSkinnedMesh || mesh.userData.outfit!=='designed'
        || !['top','bottom'].includes(mesh.userData.clothingSlot)
        || mesh.skeleton.bones.some(b=>!bones.has(b.name)))throw new Error('Incompatible garment rig');
      for(const mesh of meshes){
        const skeleton=new THREE.Skeleton(mesh.skeleton.bones.map(b=>bones.get(b.name)),mesh.skeleton.boneInverses.map(m=>m.clone()));
        model.attach(mesh);mesh.name='Designed_'+mesh.name;mesh.bind(skeleton,mesh.bindMatrix.clone());
      }
    }
  }catch(error){report({type:'error',message:'Designed clothing unavailable; built-ins retained: '+String(error)});}
  outfitNodes=[];model.traverse(node=>{if(outfitIds.includes(node.userData?.outfit))outfitNodes.push(node);});
  availableOutfits=outfitNodes.length?[...new Set(outfitNodes.map(node=>node.userData.outfit))]:[defaultOutfit];
  if(storybookBody)availableOutfits=availableOutfits.filter(name=>currentOutfitIds.includes(name));
  initializePalettes();
  // Select clothing before adding the model to the scene, including on reloads.
  const initialOutfit=wardrobeToken(stageParameters.get('outfit'))??defaultOutfit;
  applyOutfit(wardrobeAvailable(initialOutfit)?initialOutfit:
    [defaultOutfit,'modern',...availableOutfits].find(name=>wardrobeAvailable(name)));
  const bounds=new THREE.Box3().setFromObject(model), size=bounds.getSize(new THREE.Vector3());
  sourceHeight=size.y;
  // Keep the established body scale when footwear adds height. New/unannotated
  // characters still fit automatically using their own bounds.
  const referenceHeight=Number(gltf.parser?.json?.asset?.extras?.referenceHeightM);
  const scale=1.73/(Number.isFinite(referenceHeight)&&referenceHeight>.1&&referenceHeight<5
    ?referenceHeight:Math.max(size.y,.001));model.scale.multiplyScalar(scale);
  locomotionScale=scale;
  bounds.setFromObject(model);const center=bounds.getCenter(new THREE.Vector3());
  model.position.x-=center.x;model.position.z-=center.z;model.position.y-=bounds.min.y;
  group.add(model);mixer=new THREE.AnimationMixer(model);
  // Older original/revision assets may retain retired bundled demos. Their
  // tracks are not registered; new custom clip names remain available.
  const retiredBuiltinClips=new Set(['hip_sway','shoulder_shimmy','playful_strut',
    'step_touch','body_sway','jazz_turn','hair_flick','confident_pose',
    'side_groove','playful_spin','twerk']);
  for(const clip of gltf.animations) if(!retiredBuiltinClips.has(clip.name)) clips[clip.name]=clip;
  const authoredGaits=gltf.parser?.json?.asset?.extras?.locomotion??{};
  for(const name of Object.keys(locomotionSpeed)){
    const info=authoredGaits[name];
    if(Number.isFinite(info?.speedMps)&&info.speedMps>=.05&&info.speedMps<=2)locomotionSpeed[name]=info.speedMps;
    const neutral=info?.neutralPhase??info?.stopPhase;
    if(Number.isFinite(neutral)&&neutral>=0&&neutral<1)locomotionStopPhase[name]=neutral;
  }
  const expectedTextures=new Set((gltf.parser?.json?.materials??[])
    .filter(material=>material.pbrMetallicRoughness?.baseColorTexture).map(material=>material.name));
  const loadedTextures=new Set();
  model.traverse(mesh=>{
    if(mesh.isBone && mesh.name==='jaw'){jaw=mesh;jawPose=jaw.quaternion.clone();}
    if(mesh.isMesh){mesh.frustumCulled=false;
      for(const material of (Array.isArray(mesh.material)?mesh.material:[mesh.material])){
        if(expectedTextures.has(material.name)&&material.map)loadedTextures.add(material.name);
        // MakeHuman's opaque skin can export with blend enabled merely because
        // its texture carries an alpha channel. Keep skin depth ordering solid.
        if(/Harley_Body\.(body|high-poly|teeth_base|tongue01)$/.test(material.name)){
          material.transparent=false;material.opacity=1;material.depthWrite=true;material.needsUpdate=true;
        }else if(/Harley_Body\.(eyebrow|eyelashes)/.test(material.name)){
          material.transparent=false;material.alphaTest=.5;material.depthWrite=true;material.needsUpdate=true;
        }else if(material.name.startsWith('Layered hair ')){
          // Fine strands average below .5 in distant mip levels. Multisample
          // coverage keeps the silhouette without losing entire hair cards.
          material.transparent=false;material.alphaTest=.2;material.alphaToCoverage=true;
          material.depthWrite=true;material.needsUpdate=true;
        }
      }
      if(mesh.morphTargetDictionary) faceMeshes.push(mesh);
    }
  });
  textureStatus={expected:expectedTextures.size,loaded:loadedTextures.size,
    missing:[...expectedTextures].filter(name=>!loadedTextures.has(name))};
  // Export bounds can describe an unposed shoe. Establish the actual idle pose
  // before placing the soles on the floor, especially with raised heels.
  play('idle');mixer.update(0);group.updateMatrixWorld(true);
  model.traverse(mesh=>{if(mesh.isSkinnedMesh){mesh.skeleton.update();mesh.computeBoundingBox();}});
  bounds.setFromObject(model);groundingCorrection=bounds.min.y;
  model.position.y-=groundingCorrection;group.updateMatrixWorld(true);
  bounds.setFromObject(model);initialFloorY=bounds.min.y;modelHeightM=bounds.max.y-bounds.min.y;
  resize();
  secondary=new SecondaryMotion(model,gltf.parser?.json?.asset?.extras?.bodySpringLimitsM??{},gltf.parser?.json?.asset?.extras?.bodySpringProfiles??{});secondary.setStrength(physicsStrength);
  poseTransition=new PoseTransition(model);
  expressions=new ExpressionLayer(model);
  document.getElementById('loading').remove();
  readyToReport=true;
  if(textureStatus.missing.length)report({type:'error',message:'Some local character textures could not load.'});
},undefined,error=>{document.getElementById('loading').textContent='Could not load local character';report({type:'avatar_load_failed',message:String(error)});});

function resize(){
  const w=Math.max(1,window.innerWidth),h=Math.max(1,window.innerHeight);renderer.setSize(w,h);
  if(overlayMode){
    const floorPaddingFraction=.02,characterHeightFraction=.90;
    const span=modelHeightM/characterHeightFraction,halfWidth=span*w/h/2;
    camera.left=-halfWidth;camera.right=halfWidth;camera.top=span/2;camera.bottom=-span/2;
    const targetY=span*(.5-floorPaddingFraction);
    camera.position.set(0,targetY,4);camera.lookAt(0,targetY,0);
    camera.updateProjectionMatrix();camera.updateMatrixWorld(true);
    const floorNdc=new THREE.Vector3(0,0,0).project(camera);
    const pixelsPerMeter=h/span;
    overlayFraming={modelHeightM,displayedHeightM:modelHeightM,
      projectedHeightPixels:modelHeightM*pixelsPerMeter,pixelsPerMeter,
      floorInsetPixels:h*(floorNdc.y+1)/2,floorPaddingFraction,characterHeightFraction,
      walkSpeedMps:locomotionSpeed.walk*locomotionScale,
      locomotion:Object.fromEntries(Object.entries(locomotionSpeed).map(([name,speed])=>[name,{speedMps:speed*locomotionScale,cycleSeconds:gaitCycle(name),stopPhase:locomotionStopPhase[name]}])),
      viewportWidth:w,viewportHeight:h};
  }else{camera.aspect=w/h;camera.updateProjectionMatrix();}
}
window.addEventListener('resize',resize);resize();
function frame(now){requestAnimationFrame(frame);if(!active || now-lastFrame<33)return;
  const delta=Math.min((now-lastFrame)/1000,.25);lastFrame=now;elapsed+=delta;
  if(mixer){
    expressions?.restore();
    secondary?.restore();
    if(jaw&&jawPose)jaw.quaternion.copy(jawPose);
    if(overlayMode){
      group.position.set(0,0,0);
      if(desktopTurnPending&&elapsed>=desktopSettleUntil&&!desktopMotion.walking&&!desktopMotion.preparing&&actionFacing===null){
        desktopTurnPending=false;beginActionTurn(desktopMotion.facing*Math.PI/2,.55);
      }
      const travelling=desktopMotion.walking||desktopMotion.preparing;
      const target=travelling?desktopMotion.facing*Math.PI/2:
        (actionFacing??(elapsed<desktopSettleUntil?desktopArrivalHeading:desktopMotion.facing*Math.PI/2));
      const turn=Math.atan2(Math.sin(target-group.rotation.y),Math.cos(target-group.rotation.y));
      // A bounded visual pivot; native movement never changes this group's position.
      if(!actionTurn)group.rotation.y+=turn*(1-Math.exp(-delta*10));
      if(desktopMotion.walking){
        const name=desktopMotion.clip;
        play(name,.25,desktopMotion.distanceMeters===null?desktopMotion.speed/(locomotionSpeed[name]*locomotionScale):0);
        if(desktopMotion.distanceMeters!==null)syncGaitPhase(currentAction,name,desktopMotion.distanceMeters,desktopPhaseOffset);
      }else if(!desktopMotion.preparing&&pendingDesktopCommand&&elapsed>=desktopSettleUntil){
        const queued=pendingDesktopCommand;pendingDesktopCommand=null;command(queued);
      }
    }
    if(moving){
      if(elapsed<moving.start){
        const align=(elapsed-moving.alignStart)/moving.alignDuration;
        group.rotation.y=moving.alignFrom+moving.turn*easeTravel(align);
      }else{
        // Facing is fixed before translation, so gait and route share an axis.
        group.rotation.y=moving.alignFrom+moving.turn;
        const sample=travelSample(moving.profile,elapsed-moving.start);
        const next=moving.from.clone().lerp(moving.target,sample.distance/moving.distance);
        play(moving.clip,.25,0);
        syncGaitPhase(currentAction,moving.clip,sample.distance,moving.phaseOffset);
        group.position.copy(next);
      }
    }
    if(actionTurn&&!moving&&!(overlayMode&&desktopMotion.walking)){
      const progress=Math.min(1,(elapsed-actionTurn.start)/actionTurn.duration);
      group.rotation.y=THREE.MathUtils.lerp(actionTurn.from,actionTurn.to,easeTravel(progress));
      if(progress===1){actionTurn=null;if(returnToFront){group.rotation.y=0;returnToFront=false;}}
    }
    mixer.update(delta);poseTransition?.update(delta);
    if(actionUntil && elapsed>=actionUntil){if(moving)group.position.copy(moving.target);actionUntil=0;moving=null;heading=group.rotation.y;play(speaking?'talk':'idle',.35);}
    if(wardrobe&&!moving){
      if(wardrobe.phase==='leaving'){
        applyOutfit(wardrobe.outfit);wardrobe.phase='returning';
        const distance=group.position.distanceTo(wardrobe.origin);
        command({clip:'walk',x:wardrobe.origin.x,z:wardrobe.origin.z,duration:distance/(locomotionSpeed.walk*locomotionScale),blend:.5,speed:1},true);
      }else if(wardrobe.phase==='returning'){
        wardrobe.phase='closing';wardrobe.until=elapsed+(poseTransition?.active?.duration??.35)+.05;
      }else if(wardrobe.phase==='closing'&&elapsed>=wardrobe.until){
        wardrobe.phase='settling';wardrobe.until=elapsed+.8;beginActionTurn(0,.75);
      }else if(elapsed>=wardrobe.until){
        const queuedOutfit=wardrobe.queued;wardrobe=null;report({type:'outfit',outfit,transition:false});
        if(queuedOutfit&&queuedOutfit!==outfit)setOutfit({outfit:queuedOutfit,transition:true});
        if(pendingWardrobeCommand){const queued=pendingWardrobeCommand;pendingWardrobeCommand=null;command(queued);}
      }
    }
    if(!actionUntil&&!(overlayMode&&(desktopMotion.walking||desktopMotion.preparing))){const energy=Number(state.energy??.6);play(speaking?'talk':'idle',.4,.85+Math.min(1,Math.max(0,energy))*.3);}
    if(jaw){jawPose.copy(jaw.quaternion);if(speaking)jaw.rotateX(.025+.055*Math.abs(Math.sin(elapsed*13)));}
    // A simple speaking cue, deliberately not presented as phoneme lip sync.
    // Authored eyelids blink on a deterministic cadence; explicit expressions
    // are applied afterward and can override this neutral resting behavior.
    const blinkPhase=elapsed%5.3;
    const blinkAmount=blinkPhase<5.08?0:blinkPhase<5.18
      ?THREE.MathUtils.smoothstep(blinkPhase,5.08,5.18)
      :1-THREE.MathUtils.smoothstep(blinkPhase,5.18,5.3);
    for(const mesh of faceMeshes){
      const keys=mesh.morphTargetDictionary;
      const mouth=keys.MouthOpen??keys.mouth_open??keys.Talk;
      if(mouth!==undefined)mesh.morphTargetInfluences[mouth]=speaking?.15+.22*Math.abs(Math.sin(elapsed*13)):0;
      const blink=keys.Blink??keys.blink;
      if(blink!==undefined)mesh.morphTargetInfluences[blink]=blinkAmount;
    }
    expressions?.update(delta);
    secondary?.update(delta);
  }
  if(viewTransition){
    const progress=Math.min(1,(elapsed-viewTransition.start)/viewTransition.duration);
    const eased=easeTravel(progress);
    controls.target.copy(viewTransition.fromTarget).lerp(viewTransition.toTarget,eased);
    const from=viewTransition.fromOrbit,to=viewTransition.toOrbit;
    const orbit=new THREE.Spherical(THREE.MathUtils.lerp(from.radius,to.radius,eased),
      THREE.MathUtils.lerp(from.phi,to.phi,eased),THREE.MathUtils.lerp(from.theta,to.theta,eased));
    camera.position.setFromSpherical(orbit).add(controls.target);
    if(progress===1){camera.position.copy(viewTransition.to);viewTransition=null;controls.enabled=true;controls.enableDamping=true;}
  }
  controls?.update();renderer.render(scene,camera);
  if(readyToReport){
    readyToReport=false;renderedReady=true;
    report({type:'ready',clips:Object.keys(clips),isOverlay:overlayMode,overlayFraming,avatarFamily,outfit,availableOutfits:[...availableOutfits],palettes:paletteSnapshot(),defaults:paletteSnapshot(true),
      renderer:window.pandoraAvatar.inspect().renderer});
  }
  frames++;if(now-frameWindow>=1000){fps=frames*1000/(now-frameWindow);frames=0;frameWindow=now;}
}
requestAnimationFrame(frame);
