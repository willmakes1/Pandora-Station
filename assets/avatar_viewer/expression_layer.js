// Additive, reversible face presentation over the currently animated pose.
// No random expressions; the controller supplies an explicitly chosen preset.
export class ExpressionLayer {
  constructor(model) { this.model=model;this.saved=[];this.active=null; }
  set(value,duration=4,blend=.4) {
    this.restore();
    this.active=value?{value,duration,blend,elapsed:0}:null;
  }
  restore() {
    for(const item of this.saved){
      if(item.bone)item.bone.quaternion.copy(item.quaternion);
      else item.mesh.morphTargetInfluences[item.index]=item.weight;
    }
    this.saved=[];
  }
  update(delta) {
    const active=this.active;if(!active)return;
    active.elapsed+=delta;
    if(active.elapsed>=active.duration){this.active=null;return;}
    const strength=Math.max(0,Math.min(1,active.elapsed/active.blend,(active.duration-active.elapsed)/active.blend));
    const smooth=strength*strength*(3-2*strength);
    this.model.traverse(mesh=>{
      if(!mesh.morphTargetDictionary)return;
      for(const [name,target] of Object.entries(active.value.weights??{})){
        const index=mesh.morphTargetDictionary[name];if(index===undefined)continue;
        const weight=mesh.morphTargetInfluences[index];
        this.saved.push({mesh,index,weight});
        mesh.morphTargetInfluences[index]=weight+(target-weight)*smooth;
      }
    });
    for(const [name,angles] of Object.entries(active.value.bones??{})){
      const bone=this.model.getObjectByName(name);if(!bone?.isBone)continue;
      this.saved.push({bone,quaternion:bone.quaternion.clone()});
      bone.rotateX(angles[0]*smooth);bone.rotateY(angles[1]*smooth);bone.rotateZ(angles[2]*smooth);
    }
  }
}
