import * as THREE from './vendor/three.module.js';
import { Spring } from './spring.js';
export const BODY_SPRING=Object.freeze({frequency:2.8,damping:.4,limit:.03});
export const BODY_DRIVE=Object.freeze({x:6.8,y:8.0,z:6.8});
function bodyProfile(limit, requested){
  if(requested===undefined)return {...BODY_SPRING,limit,drive:BODY_DRIVE};
  const valid=requested&&typeof requested==='object'&&
    Number.isFinite(requested.frequency)&&requested.frequency>=1&&requested.frequency<=8&&
    Number.isFinite(requested.damping)&&requested.damping>=.1&&requested.damping<=2&&
    requested.drive&&['x','y','z'].every(k=>Number.isFinite(requested.drive[k])&&requested.drive[k]>=0&&requested.drive[k]<=BODY_DRIVE[k]);
  return valid?{frequency:requested.frequency,damping:requested.damping,limit,drive:{...requested.drive}}:
    {...BODY_SPRING,limit:0,drive:BODY_DRIVE};
}
export const HAIR_SPRINGS=Object.freeze({
  root:Object.freeze({frequency:2.6,damping:.65,limit:.14,drive:5.5}),
  mid:Object.freeze({frequency:2.15,damping:.65,limit:.20,drive:7.0}),
  tip:Object.freeze({frequency:1.75,damping:.65,limit:.24,drive:8.0}),
});

// Only explicitly authored local deform bones receive motion. No scale changes,
// mesh inflation, or unbounded cloth simulation; the skin weights blend the effect.
export class SecondaryMotion {
  constructor(model,bodyLimits={},bodyProfiles={}){
    this.model=model;this.strength=.5;this.nodes=[];
    const allowed={hair_l:'hair',hair_r:'hair',hair_l_mid:'hair',hair_r_mid:'hair',hair_l_tip:'hair',hair_r_tip:'hair',
      chest_l:'body',chest_r:'body',glute_l:'body',glute_r:'body'};
    model.updateMatrixWorld(true);
    model.traverse(bone=>{
      const kind=allowed[bone.name];if(!bone.isBone||!kind)return;
      const role=kind==='hair'?(bone.name.endsWith('_tip')?'tip':bone.name.endsWith('_mid')?'mid':'root'):null;
      const requested=bodyLimits?.[bone.name];
      const limit=requested===undefined?BODY_SPRING.limit:
        Number.isFinite(requested)&&requested>=0?Math.min(requested,BODY_SPRING.limit):0;
      const profile=role?HAIR_SPRINGS[role]:bodyProfile(limit,bodyProfiles?.[bone.name]);
      this.nodes.push({bone,kind,position:bone.position.clone(),quaternion:bone.quaternion.clone(),
        role,profile,anchor:new THREE.Vector3(),authoredWorld:new THREE.Quaternion(),previousWorld:null,
        angularVelocity:new THREE.Vector3(),filteredAngular:new THREE.Vector3(),appliedAngle:0,
        previous:null,velocity:new THREE.Vector3(),filtered:new THREE.Vector3(),
        springs:Array.from({length:3},()=>new Spring(profile.frequency,profile.damping,profile.limit)),
        offset:new THREE.Vector3(),appliedOffset:0,rotation:new THREE.Quaternion()});
    });
    const byBone=new Map(this.nodes.map(n=>[n.bone,n]));
    for(const n of this.nodes)n.parentHair=byBone.get(n.bone.parent)?.kind==='hair'?byBone.get(n.bone.parent):null;
    this._v=new THREE.Vector3();this._q=new THREE.Quaternion();this._s=new THREE.Vector3();
  }
  setStrength(value){const wasDisabled=this.strength===0;this.strength=Number.isFinite(value)?THREE.MathUtils.clamp(value,0,1):.5;if(!this.strength||wasDisabled)this.reset();}
  restore(){for(const n of this.nodes){n.bone.position.copy(n.position);n.bone.quaternion.copy(n.quaternion);}}
  reset(){this.restore();for(const n of this.nodes){for(const spring of n.springs)spring.reset();n.appliedOffset=n.appliedAngle=0;n.previous=n.previousWorld=null;
    n.velocity.set(0,0,0);n.filtered.set(0,0,0);n.angularVelocity.set(0,0,0);n.filteredAngular.set(0,0,0);n.offset.set(0,0,0);}}
  update(delta){
    this.model.updateWorldMatrix(true,true);
    // Sample the authored hierarchy before any secondary rotations. Feeding a
    // parent's already-sprung acceleration back into its child causes jitter.
    for(const n of this.nodes){n.bone.getWorldPosition(n.anchor);n.bone.getWorldQuaternion(n.authoredWorld);}
    for(const n of this.nodes){
      n.appliedOffset=n.appliedAngle=0;
      n.position.copy(n.bone.position);n.quaternion.copy(n.bone.quaternion);
      const anchor=n.anchor;
      if(!n.previous||!Number.isFinite(delta)||delta<=0||delta>.15||anchor.distanceTo(n.previous)>.3){
        n.previous=anchor.clone();n.previousWorld=n.authoredWorld.clone();n.velocity.set(0,0,0);n.filtered.set(0,0,0);
        n.angularVelocity.set(0,0,0);n.filteredAngular.set(0,0,0);n.offset.set(0,0,0);
        for(const spring of n.springs)spring.reset();continue;
      }
      const velocity=anchor.clone().sub(n.previous).divideScalar(delta);
      const acceleration=velocity.clone().sub(n.velocity).divideScalar(delta).clampLength(0,20);
      n.filtered.lerp(acceleration,1-Math.exp(-delta*16));
      n.previous.copy(anchor);n.velocity.copy(velocity);
      if(!this.strength)continue;
      if(n.kind==='hair'){
        // Root, middle and tip have successively slower angular responses.
        // Their fixed local translations preserve segment lengths exactly.
        const dq=n.authoredWorld.clone().multiply(n.previousWorld.clone().invert());
        if(dq.w<0)dq.set(-dq.x,-dq.y,-dq.z,-dq.w);
        const axis=new THREE.Vector3(dq.x,dq.y,dq.z),length=axis.length();
        const angular=length>1e-8?axis.multiplyScalar(2*Math.atan2(length,dq.w)/(length*delta)):axis;
        const angularAcceleration=angular.clone().sub(n.angularVelocity).divideScalar(delta).clampLength(0,20);
        n.filteredAngular.lerp(angularAcceleration,1-Math.exp(-delta*12));
        n.angularVelocity.copy(angular);n.previousWorld.copy(n.authoredWorld);
        this._q.copy(n.authoredWorld).invert();
        const local=n.filtered.clone().applyQuaternion(this._q);
        const torque=n.filteredAngular.clone().applyQuaternion(this._q);
        const parentLag=n.parentHair?n.parentHair.offset.clone().applyQuaternion(n.parentHair.authoredWorld).applyQuaternion(this._q):new THREE.Vector3();
        const follow=.22*Math.pow(2*Math.PI*n.profile.frequency,2);
        // A loose wavy tail also twists behind a head turn. Previously the
        // longitudinal axis was forced to zero, so pure yaw could look rigid.
        // Small bounded torsion shares the existing chain solver and caps.
        const torsion=n.role==='root'?.12:n.role==='mid'?.24:.32;
        n.offset.set(n.springs[0].advance(delta,(-local.z*n.profile.drive-torque.x*.75)*this.strength+parentLag.x*follow),
          n.springs[1].advance(delta,-torque.y*torsion*this.strength+parentLag.y*follow*.5),
          n.springs[2].advance(delta,(local.x*n.profile.drive-torque.z*.75)*this.strength+parentLag.z*follow));
        n.offset.clampLength(0,n.profile.limit);n.appliedAngle=n.offset.length();
        if(n.appliedAngle>1e-9){n.rotation.setFromAxisAngle(this._v.copy(n.offset).divideScalar(n.appliedAngle),n.appliedAngle);n.bone.quaternion.multiply(n.rotation);}
      }else{
        const f=n.filtered;
        n.offset.set(n.springs[0].advance(delta,-f.x*n.profile.drive.x*this.strength),
          n.springs[1].advance(delta,-f.y*n.profile.drive.y*this.strength),
          n.springs[2].advance(delta,-f.z*n.profile.drive.z*this.strength));
        // The garment envelope is a total world displacement, not three
        // independent limits that could combine to sqrt(3) times that distance.
        n.offset.clampLength(0,n.profile.limit);
        n.appliedOffset=n.offset.length();
        n.bone.parent.getWorldQuaternion(this._q).invert();
        n.bone.parent.getWorldScale(this._s);
        n.offset.applyQuaternion(this._q).divide(this._s);
        n.bone.position.add(n.offset);
      }
    }
    this.model.updateMatrixWorld(true);
  }
  inspect(){return {strength:this.strength,bodySpring:BODY_SPRING,bodyDrive:BODY_DRIVE,bones:this.nodes.map(n=>n.bone.name),
    body:this.nodes.filter(n=>n.kind==='body').map(n=>({bone:n.bone.name,offsetM:n.appliedOffset,limitM:n.profile.limit,
      frequency:n.profile.frequency,damping:n.profile.damping,drive:n.profile.drive})),
    maximumOffset:Math.max(0,...this.nodes.filter(n=>n.kind==='body').map(n=>n.appliedOffset)),
    hair:this.nodes.filter(n=>n.kind==='hair').map(n=>({bone:n.bone.name,role:n.role,angleRadians:n.appliedAngle,limitRadians:n.profile.limit})),
    maximumHairAngle:Math.max(0,...this.nodes.filter(n=>n.kind==='hair').map(n=>n.appliedAngle))};}
}
