"""Root-owned geometry inspection. Run only through the fixed VM executor."""
import hashlib
import json
import math
from pathlib import Path
import sys


def main():
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
    params=json.loads(args[0]); path=Path('/data')/params['path']
    with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    errors=[]; details={}; expected=params.get('dimensions_mm')
    if path.suffix.lower() in {'.step','.stp'}:
        import cadquery as cq
        import harley_cad as hc
        model=cq.importers.importStep(str(path))
        details=hc.report(model,expected_dimensions=expected)
        components=details.get('solids',0)
        dims=details.get('dimensions_mm',[])
        errors.extend(details['errors'])
        if params.get('min_wall_mm'):
            errors.append('Sampled wall-thickness inspection requires an STL export; STEP validity alone does not establish thickness.')
    else:
        import bpy,bmesh
        from mathutils.bvhtree import BVHTree
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.stl_import(filepath=str(path))
        objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
        if len(objects)!=1: raise ValueError('Expected one imported STL mesh')
        bm=bmesh.new();bm.from_mesh(objects[0].data)
        bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-7)
        bm.normal_update()
        if not bm.verts or not bm.faces: raise ValueError('Empty STL geometry')
        coords=[v.co for v in bm.verts]
        dims=[max(v[a] for v in coords)-min(v[a] for v in coords) for a in range(3)]
        bad=sum(not e.is_manifold for e in bm.edges)
        volume=bm.calc_volume(signed=True)
        remaining=set(bm.verts); components=0
        while remaining:
            components+=1
            stack=[remaining.pop()]
            while stack:
                for edge in stack.pop().link_edges:
                    for vertex in edge.verts:
                        if vertex in remaining:
                            remaining.remove(vertex); stack.append(vertex)
        details={'vertices':len(bm.verts),'faces':len(bm.faces),'nonmanifold_edges':bad,'signed_volume_mm3':volume,
                 'connected_components':components}
        if bad: errors.append('STL has non-manifold or boundary edges.')
        if volume<=0: errors.append('STL has non-positive signed volume; check face orientation.')
        if 'min_wall_mm' in params:
            tree=BVHTree.FromBMesh(bm); faces=list(bm.faces);distances=[]
            stride=max(1,math.ceil(len(faces)/256))
            for face in faces[::stride]:
                direction=-face.normal; point=face.calc_center_median()+direction*1e-5
                hit,normal,index,distance=tree.ray_cast(point,direction)
                if hit is not None: distances.append(float(distance)+1e-5)
            details.update(thickness_samples=len(distances),sampled_min_wall_mm=min(distances) if distances else None)
            if not distances or min(distances)<params['min_wall_mm']-1e-4: errors.append('Sampled wall thickness is below the requested threshold or could not be measured.')
        bm.free()
    if params.get('max_components') is not None and components>params['max_components']:
        errors.append(f'Expected at most {params["max_components"]} connected components/solids; found {components}.')
    valid_dims=len(dims)==3 and all(math.isfinite(x) and x>0 for x in dims)
    if not valid_dims: errors.append('Invalid dimensions.')
    if expected and any(not math.isclose(x,y,abs_tol=.01,rel_tol=1e-5) for x,y in zip(dims,expected)): errors.append('Dimensions differ from requested values.')
    from print_workshop import check_print_envelope
    envelope=check_print_envelope(dims) if valid_dims else {'fits_axis_aligned':False,'reason':'Invalid dimensions.'}
    if not envelope['fits_axis_aligned']: errors.append('Part does not fit the printer planning envelope.')
    print('PANDORA_GEOMETRY '+json.dumps({'source':'pandora.fixed_geometry_probe','path':params['path'],
        'area':'data','sha256':digest,'bytes':path.stat().st_size,'passed':not errors,'errors':errors,
        'dimensions_mm':dims,'measurements':details,'print_envelope':envelope,'geometry_executed':True,
        'physical_print_verified':False,'limits':'STEP validity or STL topology and optional sampled ray thickness only; not strength, exhaustive self-intersection detection, fit calibration or physical print proof.'}))


if __name__=='__main__': main()
