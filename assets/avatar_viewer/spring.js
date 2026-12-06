// Bounded damped oscillator. Small fixed substeps keep low-frame-rate playback stable.
export class Spring {
  constructor(frequency=3, damping=.7, limit=.01) {
    this.frequency=frequency; this.damping=damping; this.limit=limit;
    this.value=0;this.velocity=0;
  }
  reset(){this.value=0;this.velocity=0;}
  advance(delta,force){
    if(!Number.isFinite(delta)||delta<=0||!Number.isFinite(force))return this.value;
    if(delta>.2){this.reset();return 0;}
    const steps=Math.max(1,Math.ceil(delta*120)),h=delta/steps,w=2*Math.PI*this.frequency;
    force=Math.max(-40,Math.min(40,force));
    for(let i=0;i<steps;i++){
      this.velocity+=(force-w*w*this.value-2*this.damping*w*this.velocity)*h;
      this.value+=this.velocity*h;
      if(Math.abs(this.value)>this.limit){this.value=Math.sign(this.value)*this.limit;this.velocity=0;}
    }
    return this.value;
  }
}
