import * as THREE from './vendor/three.module.js';
const smooth=t=>{t=THREE.MathUtils.clamp(t,0,1);return t*t*t*(10+t*(-15+6*t));};
const vector=()=>new THREE.Vector3(),quaternion=()=>new THREE.Quaternion();

// Blend from the displayed pose rather than a stack of partially weighted
// actions. On locomotion arrival, place each foot with a short closing step.
// This is a bounded transition solver, not a general locomotion/terrain system.
export class PoseTransition {
  constructor(model){
    this.model=model;this.bones=[];this.legs=[];this.active=null;this.maxReachError=0;
    this.history=null;
    model.traverse(bone=>{if(bone.isBone)this.bones.push(bone);});
    for(const side of ['l','r']){
      const leg={side,thigh:model.getObjectByName('thigh_'+side),calf:model.getObjectByName('calf_'+side),
        foot:model.getObjectByName('foot_'+side),points:[]};
      if(leg.thigh&&leg.calf&&leg.foot)this.legs.push(leg);
    }
    // Sole points come from the actual exported footwear and inverse bind
    // matrices. No hardcoded heel dimensions or stale source pivots are used.
    model.traverse(mesh=>{
      if(!mesh.isSkinnedMesh||!/boot|shoe/i.test(mesh.name))return;
      const {position,skinIndex,skinWeight}=mesh.geometry.attributes;
      if(!position||!skinIndex||!skinWeight)return;
      for(const leg of this.legs){
        const index=mesh.skeleton.bones.indexOf(leg.foot);if(index<0)continue;
        const descendants=new Set();leg.foot.traverse(bone=>{const joint=mesh.skeleton.bones.indexOf(bone);if(joint>=0)descendants.add(joint);});
        const transform=mesh.skeleton.boneInverses[index].clone().multiply(mesh.bindMatrix);
        for(let i=0;i<position.count;i++){
          let weight=0;for(let slot=0;slot<4;slot++)if(descendants.has(skinIndex.getComponent(i,slot)))weight+=skinWeight.getComponent(i,slot);
          if(weight>.999)leg.points.push(vector().fromBufferAttribute(position,i).applyMatrix4(transform));
        }
      }
    });
  }
  feet(){
    this.model.updateMatrixWorld(true);
    const inverse=this.model.getWorldQuaternion(quaternion()).invert();
    return this.legs.map(leg=>({position:this.model.worldToLocal(leg.foot.getWorldPosition(vector())),
      rotation:inverse.clone().multiply(leg.foot.getWorldQuaternion(quaternion()))}));
  }
  begin(seconds,fromName,toName){
    if(!this.bones.length)return;
    const closing=['walk','playful_strut'].includes(fromName)&&['idle','talk'].includes(toName)&&this.legs.length===2;
    this.active={time:0,duration:Math.max(closing?1.35:.15,Math.min(2,seconds)),closing,
      pose:this.bones.map((bone,i)=>({position:bone.position.clone(),rotation:bone.quaternion.clone(),
        velocity:this.history?.[i]?.velocity.clone()??vector(),
        angularVelocity:this.history?.[i]?.angularVelocity.clone()??vector()})),
      feet:closing?this.feet():[],first:null};
    this.maxReachError=0;
  }
  remember(delta){
    // Retain the evaluated pose (before springs). A snapshot-only fade arrests
    // outgoing motion at every command, even when the source is still moving.
    if(!this.history){this.history=this.bones.map(bone=>({position:bone.position.clone(),
      rotation:bone.quaternion.clone(),velocity:vector(),angularVelocity:vector()}));return;}
    const change=quaternion();
    for(let i=0;i<this.bones.length;i++){
      const bone=this.bones[i],last=this.history[i],{velocity,angularVelocity}=last;
      velocity.set(0,0,0);angularVelocity.set(0,0,0);
      if(delta>0&&delta<=.1){
        velocity.copy(bone.position).sub(last.position).divideScalar(delta).clampLength(0,1);
        change.copy(last.rotation).invert().multiply(bone.quaternion).normalize();
        if(change.w<0)change.set(-change.x,-change.y,-change.z,-change.w);
        const sine=Math.hypot(change.x,change.y,change.z);
        if(sine>1e-8)angularVelocity.set(change.x,change.y,change.z)
          .multiplyScalar(2*Math.atan2(sine,change.w)/(sine*delta)).clampLength(0,8);
      }
      last.position.copy(bone.position);last.rotation.copy(bone.quaternion);
    }
  }
  solve(leg,target,rotation){
    const h=leg.thigh.getWorldPosition(vector()),m=leg.calf.getWorldPosition(vector()),f=leg.foot.getWorldPosition(vector());
    const upper=h.distanceTo(m),lower=m.distanceTo(f),axis=target.clone().sub(h),actual=axis.length();
    const distance=THREE.MathUtils.clamp(actual,Math.abs(upper-lower)+1e-5,upper+lower-1e-5);axis.normalize();
    this.maxReachError=Math.max(this.maxReachError,Math.abs(actual-distance));
    const plane=m.clone().sub(h).addScaledVector(axis,-m.clone().sub(h).dot(axis));
    if(plane.lengthSq()<1e-10)plane.set(0,0,1).addScaledVector(axis,-axis.z);
    plane.normalize();
    const along=(upper*upper-lower*lower+distance*distance)/(2*distance);
    const knee=h.clone().addScaledVector(axis,along).addScaledVector(plane,Math.sqrt(Math.max(0,upper*upper-along*along)));
    const aim=(bone,oldDirection,newDirection)=>{
      const world=quaternion().setFromUnitVectors(oldDirection.normalize(),newDirection.normalize()).multiply(bone.getWorldQuaternion(quaternion()));
      bone.quaternion.copy(bone.parent.getWorldQuaternion(quaternion()).invert().multiply(world));
      bone.updateWorldMatrix(false,true);
    };
    aim(leg.thigh,m.clone().sub(h),knee.clone().sub(h));
    const joint=leg.calf.getWorldPosition(vector()),ankle=leg.foot.getWorldPosition(vector());
    const reachable=h.clone().addScaledVector(axis,distance);
    aim(leg.calf,ankle.sub(joint),reachable.sub(joint));
    leg.foot.quaternion.copy(leg.foot.parent.getWorldQuaternion(quaternion()).invert().multiply(rotation));
    leg.foot.updateWorldMatrix(false,true);
  }
  update(delta){
    const state=this.active;if(!state){this.remember(delta);return;}
    state.time+=delta;const progress=Math.min(1,state.time/state.duration),amount=smooth(progress);
    const destination=state.closing?this.feet():[];
    if(state.closing&&state.first===null){
      const distance=destination.map((foot,i)=>foot.position.distanceTo(state.feet[i].position));
      const height=state.feet.map((foot,i)=>{
        const points=this.legs[i].points;if(!points.length)return foot.position.y;
        return foot.position.y+Math.min(...points.map(point=>point.clone().applyQuaternion(foot.rotation).y));
      });
      // If interrupted mid-swing, finish lowering that foot before moving the
      // planted one. At double support, close the larger displacement first.
      state.first=Math.abs(height[0]-height[1])>.012?(height[0]>height[1]?0:1):(distance[0]>distance[1]?0:1);
    }
    for(let i=0;i<this.bones.length;i++){
      const bone=this.bones[i],old=state.pose[i];
      bone.position.lerpVectors(old.position,bone.position,amount);
      // slerpQuaternions first copies its first argument into this. Passing
      // this as the destination therefore overwrites the target and freezes
      // rotation until the transition ends. Keep the evaluated target intact.
      bone.quaternion.slerpQuaternions(old.rotation,bone.quaternion.clone(),amount);
      // Preserve outgoing velocity at t=0, then decay it smoothly to zero at
      // the destination. Limit the carry to upper-body joints during planted
      // closing steps; their leg/root trajectory belongs to the contact solver.
      const contactJoint=state.closing&&(/^(Root|pelvis|thigh_|calf_|foot_|ball_)/.test(bone.name));
      if(!contactJoint){
        const carry=state.time*(1-progress)**3;
        bone.position.addScaledVector(old.velocity,carry);
        const speed=old.angularVelocity.length();
        if(speed>1e-8)bone.quaternion.multiply(quaternion().setFromAxisAngle(old.angularVelocity.clone().divideScalar(speed),speed*carry));
      }
    }
    if(state.closing){
      this.model.updateMatrixWorld(true);
      const floor=this.model.worldToLocal(vector()).y;
      const worldRotation=this.model.getWorldQuaternion(quaternion());
      for(let i=0;i<this.legs.length;i++){
        const leg=this.legs[i],old=state.feet[i],goal=destination[i];
        // A narrow runway stride can leave the shoes side by side when one
        // closes first. Place that foot in a temporary wider lane, close the
        // opposite foot, then bring the first foot into the final idle lane.
        // Each planted foot remains fixed through the other foot's swing.
        let start=old,end=goal,step;
        if(i===state.first){
          const staging={position:goal.position.clone(),rotation:goal.rotation};
          staging.position.x=(leg.side==='l'?1:-1)*.085;
          if(progress<2/3){end=staging;step=THREE.MathUtils.clamp(progress*3,0,1);}
          else{start=staging;step=THREE.MathUtils.clamp((progress-2/3)*3,0,1);}
        }else step=THREE.MathUtils.clamp((progress-1/3)*3,0,1);
        const weight=smooth(step),position=start.position.clone().lerp(end.position,weight);
        const rotation=start.rotation.clone().slerp(end.rotation,weight);
        const arc=Math.sin(Math.PI*step)**2;
        position.y+=(progress>=2/3?.025:.040)*arc;position.x+=(leg.side==='l'?1:-1)*.025*arc;
        if(leg.points.length){
          let bottom=Infinity;const point=vector();
          for(const local of leg.points)bottom=Math.min(bottom,point.copy(local).applyQuaternion(rotation).y);
          position.y=Math.max(position.y,floor-bottom);
        }
        this.solve(leg,this.model.localToWorld(position),worldRotation.clone().multiply(rotation));
      }
    }
    this.remember(delta);
    if(progress===1)this.active=null;
  }
  inspect(){return {active:!!this.active,closingStep:!!this.active?.closing,progress:this.active?this.active.time/this.active.duration:1,maxReachError:this.maxReachError};}
}
