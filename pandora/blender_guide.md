# Blender design workshop

Blender 4.3+ runs offline in the configured local VM with the full `bpy`, `bmesh` and `mathutils` APIs. `import harley_blender as h` adds reusable tools; it does not limit what you can build. Save text scripts in `/work` and deliverables under `/data`. `execute_code` saves and runs complete source; `replace_lines_and_run` applies a hash-checked source repair then runs it. `write` only saves; follow with `run_script` or `run_blender`. `blender_help` retrieves this guide in pages. Read stdout, stderr and exit code. Operator Stop can interrupt a job. An exit code of zero is execution evidence, not design acceptance.

For design builds, pass `scene_output` on `run_blender`, `run_script`, `execute_code`, or `replace_lines_and_run`: for example `scene_output="project/design/revision_002.blend"`. This saves the final in-memory Blender scene after successful execution and independently reopens the actual file in a separate read-only process. The path must be a **new** `/data`-relative `.blend`; existing files are not overwritten. Check `editable_scene.status="saved_reopened"`, its actual `sha256`, and executed `source_sha256` before using it. Printing a filename or exporting STL/PNG does not save a Blender project. Omit this argument for inspection or render-only work. Scene persistence does not establish visual quality, mesh/render correspondence, external dependency availability, or printability.

Path namespaces: tool arguments `scene_input`/`scene_output` are relative to `/data`; Python runs in `/work`. With those arguments, the runner opens/saves the scene for you. If you use raw `bpy` file APIs instead, use absolute `/data/project/file.blend` paths and create the output parent; a relative `project/file.blend` wrongly targets `/work/project/file.blend`. `/work` retains source text, `/data` retains binary artifacts. Never recover a missing path by rebuilding the scene or saving a placeholder.

## Inspect and refine a saved scene

Three typed workspace tools complement full Python authoring:

- `blender_inspect(path)` opens an existing `/data`-relative `.blend` without executing embedded scripts. It returns the actual file hash, stable object identifiers, transforms, bounds, topology, and editable modifier/material properties. Use pagination instead of guessing omitted values.
- `blender_edit(path, expected_sha256, output_path, edits)` batches up to16 explicit edits to observed object identifiers and saves a **new** `.blend` revision. Edits include transforms, material inputs, vertex offsets, curve controls, named selections/topology, modifier creation/removal/order, editable exact Booleans and linked linear/radial patterns. Read the schema for exact fields. Inspect returned before/after observations; stale hashes, ambiguous identities and invalid patches fail without publishing a revision.
- `blender_preview(path, expected_sha256, output_path)` produces a small `solid`, `wireframe` or `material` image. Material mode shows each slot's unlinked Principled base colour; linked/procedural shaders use a reported viewport colour fallback. It does **not** evaluate textures, metallic response, transparency or final lighting. Solid/wireframe cannot establish whether the source has the requested palette. Read `capture_capabilities`, `palette` and `limitations` before judging colour. Reuse the returned `camera_rig_path` for comparable views.

All paths are relative to `/data`; input and new output paths must differ. Read the installed tool schema for exact fields and limits. Existing scripted Blender construction and `harley_blender` remain available for operations beyond these patch kinds. Use the actual saved revision in subsequent exports and renders: rerunning an older generator does not incorporate edits to a newer scene automatically.

A useful general sequence is inspect → make a focused change → preview the saved revision → compare the actual pixels with the project's goal → refine as needed. Register custom-script renders with `design_add_render(..., artifact_paths=["project/revision.blend", "project/revision.stl"])`, using actual observed paths belonging to those pixels; the host hashes the files. An unassociated PNG cannot establish a geometry revision. Review through `review_artifact` or the design review operations. These tools do not choose a design or declare acceptance. After visual review, inspect actual geometry/export checks and use `verify_project` with observed evidence before claiming completion.

For detailed controls, inspect one `object_id`: curves return paged `curve_controls` (`point_offset`, `point_limit`); meshes can return `element_domain` VERT/EDGE/FACE with `element_offset`/`element_limit`. Geometry pages are limited to64 elements. `curve_points` edits require the observed `expected_geometry_sha256`, spline/control indices, and explicit coordinates/handles. Bezier controls use XYZ, other spline controls XYZW; explicit handles require FREE or ALIGNED mode.

Use `selection` to save a name with its resolved VERT/EDGE/FACE indices and geometry hash. Select by explicit indices, whole-element LOCAL/WORLD bounds, FACE normal direction/minimum_dot or boundary EDGE; `expected_count` rejects an unexpected match. A `topology` edit references that name and hash for translate, face extrusion/inset/deletion, edge subdivision/bevel, or vertex merging. Geometry changes stale previous selections; inspect and resolve again. Translations/extrusions use local-space offsets. Shape-key meshes require deliberate Python reconstruction. `modifier_add` supports common modifiers and checked RNA values; `boolean` retains its cutter and unapplied exact modifier. `pattern` includes the source plus linked copies; existing modifiers/shape keys are evaluated once for copies, so a fixed Boolean cutter cannot accidentally change repeated cell geometry. These operations do not certify self-intersection-free or manufacturable output.

## Repeated cells, modular panels and surface placement

Inspect `harley_blender.repeat_cell`, `panelize_cells`, `panel_mesh`, `map_cells`, `pattern` and `geometry_hash` with `blender_api`. These are general helpers for lattices, fixtures, tiled surfaces and modular fabric; they do not require a garment. Import the **actual supplied cell** with `h.import_mesh`; retain its recorded source path/hash and verify dimensions/units. If the requested STL is absent, report the missing asset. Never invent its topology or treat a synthetic test cell as the supplied design.

`repeat_cell(cell, counts=(columns,rows), basis_u=(...), basis_v=(...), stagger=0, interfaces={...})` creates linked mesh instances on explicit lattice vectors. The source stays unchanged; optional modifiers/shape keys are evaluated once before instancing. `interfaces` maps authored names to local XYZ anchors and is metadata, not a connectivity proof. No helper automatically unions, welds, clips or repairs overlaps. A narrow wire connection, fused overlap or interlocking clearance may be intentional; evaluate it against the actual joint design.

For a saved scene using a required supplied STL, call `blender_inspect` with `path`, `source_path` and `source_sha256`. The fixed checker independently imports that STL and compares actual evaluated geometry under rigid placement, across all scene meshes regardless of object pagination. Inspect `source_geometry`: matched cells, unmatched geometry and triangle coverage. A real source cell added as decoration does not establish a complete fabric; a texture or invented similar cell is not source reuse. Scaling, deformation, fusion or retriangulation is not verified by this exact-reuse check. Retain the editable instances and run ordinary geometry/manufacturing checks separately.

`panelize_cells(cells,max_dimensions,connections=...)` partitions whole cells into groups whose evaluated bounds fit explicit scene-unit dimensions. It does not scale/cut an oversized cell, rotate/pack a bed, or infer missing connections. Explicit connections use `{a:cell_index,b:cell_index,anchor_a:[x,y,z],anchor_b:[x,y,z]}`; the report identifies cross-panel interfaces, design positions and anchor distances for reassembly. `panel_mesh(panel)` materializes only that export panel, concatenating geometry without welding. Retain the source instances and parameter script in the saved scene. Export each panel separately with `h.stl`; run the measured export through the available slicer/preflight and distinguish geometry fit from actual packing/support/joint evidence.

`map_cells(cells,target,direction=(0,0,-1),up=(0,0,1),max_distance=...,offset=...,minimum_clearance=...,connections=...)` returns new rigidly placed copies. Position the lattice above the surface; rays start at cell bounds centres. A missed ray rejects the entire mapping before creating copies. Cell geometry remains rigid, but relationships between cells can change: inspect measured edge-length ratios, sampled signed clearance and authored interface gap changes. This is not soft-body simulation or a global collision certificate. Mapping and panel reports include `unit_scale_meters`; with `h.units('mm')`, one coordinate unit is1mm.

Wire, fused, interlocking and heat-welded joints require a **physical coupon with the actual material, joining tool, temperature and process** before strength, flexibility, comfort or durability claims. An ordinary iron is not universally compatible. Keep the planned joint and coupon outcome separate from digital geometry and slicing results.

## Inspect the installed API

Before a custom render, use `h.camera_check(objects)` to inspect the current camera, evaluated bounds and clip range without moving anything. A startup camera near the origin does not frame a large imported mesh. Explicitly use `h.frame(objects, width=..., height=...)` for framing, `h.studio(objects, ...)` for framing plus lighting, or `h.render_views(...)` for matching views. `h.render(..., objects=objects, require_framing=True)` rejects missing/clipped framing before rendering; omit that opt-in guard for an intentional crop. A passing bounds check does not verify lighting, occlusion or the image itself.

For fast material/palette checks, use `blender_preview mode=material` with a named view and reuse its `camera_rig_path` for comparisons. **That camera is temporary; the saved `.blend` camera is unchanged.** Reopening the scene and calling raw `bpy.ops.render.render` still uses its original camera. `blender_inspect.camera_check` reports this mismatch; do not try to fix empty framing by repainting materials. Material preview evaluates basic unlinked colors, not full textures or lighting.

Use `mini_task` operation `blender_api`, with `symbol` rooted at `bpy`, `bmesh` or `harley_blender`, to inspect actual installed documentation. Inspect `bmesh.ops` for real operator names; inspect a chosen member for its signature and parameters. `bpy.ops` queries registered operator RNA without invoking the operator. `bpy.types` inspects type/property/function contracts; live `bpy.context` and `bpy.data` are not documentation targets. The probe runs without your workspace modules or data, creates no geometry and modifies no scene. Follow `next_call` for complete pages.

The first guide page includes compact `installed_blender_api_evidence` for mesh operators and export/verification helpers. A reported API failure can include the same host-provided evidence and inspection of the missing symbol. This is documentation, not an agent-selected tool call, source repair or successful run. Nearby names are discovery candidates, not substitutions. Read the actual failing source and API contract; author a compatible correction and execute it. Do not invent methods from English names or keep regenerating whole modules to fix one call. Check Blender version, operator context, units and return type. An export helper expects actual objects, not just their names.

For detailed concept reconstruction, inspect `harley_blender.loft`, `harley_blender.sweep`, `harley_blender.describe` and `harley_blender.render_views`. They provide real section-based mesh construction, tapered curved detail, paged scene inspection, and reproducible material/clay views. `harley_blender.uv_unwrap` and `harley_blender.pbr_material` add actual UV/image texturing from local files. The workflow and executable examples below explain how to use them together.

## Make something tangible

Write `design.py` with this content and run it with `run_blender`:

```python
import harley_blender as h
h.recipe('desk_organizer', width=180, depth=110, height=28, wall=3,
         color=(.035,.20,.17), directory='organizer',
         render_width=1280, render_height=960, samples=64)
```

This creates `/data/organizer/index.html`, a real rendered PNG, editable `.blend`, GLB, STL, `design.py`, a copy of `harley_blender.py`, and `checks.json` with measured geometry and file hashes. The organizer is a three-compartment closed mesh with rounded corners and a cable relief. Open its local HTML page or image in VM Files. `h.recipe('turned_vessel', radius=45, height=100, wall=3, directory='vessel')` demonstrates a different construction: a radial profile with actual inner wall and floor. These are provided examples; do not claim you invented or independently validated them just because they ran.

Discover and adapt their actual source instead of repeatedly selecting presets:

```python
from pathlib import Path
import harley_blender as h
print(h.recipes())  # names, purposes and editable defaults
Path('my_design.py').write_text(h.recipe_source('desk_organizer', width=220), 'utf8')
```

Then read/edit `my_design.py` and run it. The complete geometry code is ordinary Python: change the silhouette, arrangement of dividers, cutouts, radial profile, material graph, lighting or construction method. You may use all Blender APIs for an entirely new design. Recipes are starting evidence for working tools, not a substitute for the requested object.

## Decide the design before rendering

State the object's purpose, dimensions, fit/clearance, structure and visual intent. Pick a deliberate silhouette and material contrast; build recognizable primary form before decoration. A functional detail should serve the brief (cable opening, stable foot, finger relief, snap clearance). Give the principal shape room in the composition. Use a small draft while iterating, then make a clean presentation render and a detail or orthographic view that demonstrates construction. Inspect the image for clipping, noisy texture, faceting, floating parts and hidden features. Revise geometry or lighting when evidence demands it.

Use meaningful parameters rather than many unrelated coordinates. Keep the design objects in a `parts` list so floors and lights never leak into manufacturing exports. Retain source and editable modifiers. Do not describe a mesh as a finished CAD solid or as print-ready from a beauty render alone.

## Geometry and materials

All lengths below are Blender coordinate units. `h.units('mm')` means coordinate `180` represents 180 millimeters; it changes unit metadata, not existing geometry. GLB converts scene units to meters. `h.stl(..., unit='mm')` writes millimeter coordinates, since STL has no unit metadata.

| Operation | Executable API |
| --- | --- |
| Empty scene | `h.clear(); h.units('mm')`. `bpy.data.objects` has no `clear()`; to delete objects one by one use `for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)`. |
| Exact outside dimensions | `part=h.box('Body',(80,50,20),location=(0,0,10),bevel=1.2)`; applied scale, editable bevel. |
| Cylinder | `h.cylinder('Boss',radius=8,depth=12,location=(0,0,6),vertices=64)` |
| Primitives | `h.primitive('sphere','Bead',location=(0,0,5),scale=(5,5,5))`; cube/sphere/plane/cylinder/cone/torus. Default primitive sizes follow Blender. |
| Polygon extrusion | `h.extrude('Bracket',[(0,0),(40,0),(40,8),(8,8),(8,40),(0,40)],depth=4)`; simple XY polygon, no holes. |
| Rounded outline | `h.extrude('Plate',h.rounded_outline(80,50,8),4)` |
| Cut or join | `h.boolean(part,cutter)` or `h.boolean(part,other,'UNION')`; exact solver, applies result/removes cutter. For editable Boolean: `apply_result=False,remove_cutter=False`. |
| Revolved profile | `h.lathe('Cup',[(0,0),(20,0),(24,50),(21,50),(17,3),(0,3)],segments=96)`; radius/Z points traverse outside, lip, inside and floor. Axis points are welded. |
| Lofted sections | `h.loft('Taper',[[(-8,-6,0),(8,-6,0),(8,6,0),(-8,6,0)],[(-3,-2,24),(3,-2,24),(3,2,24),(-3,2,24)]])`; matching ordered XYZ rings, capped by default. Use shaped rings for buttresses, roof transitions, blades and panels. |
| Swept detail mesh | `h.sweep('Rib',[(0,0,0),(0,0,12),(3,0,18),(8,0,21)],radii=[1.8,1.5,1.1,.6],sides=16)`; open path, transported cross sections, capped real mesh. Use for ribs, roots, pipes, trim and Boolean cutters. |
| Custom topology | `h.mesh(name,vertices,faces)`; indexed polygon faces. Use `bmesh` for extrusion/welding/remeshing: `import bmesh; bm = bmesh.new(); bm.from_mesh(obj.data)`, then `bm.free()` (`from bmesh import BMesh` fails). |
| Tubular path | `h.curve('Handle',xyz_points,radius=2,closed=False)`; editable Bezier handles. |
| Text | `h.text('Label','STUDIO',size=4,depth=.2)`; transform returned object. |
| Editable modifiers | `h.modifier(part,'BEVEL',width=.6,segments=3)`; also SUBSURF/SOLIDIFY/ARRAY/NODES and full bpy modifiers. `h.apply(part)` applies the whole stack; `h.apply(part,mod)` applies one. |
| Checked edge rounding | `h.checked_bevel(part,width=.6,segments=3)` checks the evaluated solid, reduces an invalid bevel or keeps the valid unrounded base. Any compromise appears in object/report warnings; inspect the edge finish. |
| Basic material | `h.material(part,'Enamel',(.03,.18,.3),metallic=.2,roughness=.25)` |
| Procedural surface | `mat=h.surface(part,'Oak','wood',color=(.10,.035,.012),accent=(.38,.18,.055),scale=5,bump=.12,stretch=(1,1,8))` |
| Surface families | `ceramic`, `polymer`, `stone`, `wood`, `metal`: connected color variation, roughness and bump; no downloads. `surface` assigns the new material to all mesh faces. |
| Preserve/add UV layouts | `uv=h.uv_unwrap(part,uv_map='DetailUV',method='SMART',margin=.02)`; returns the UV layer. `ANGLE_BASED`/`CONFORMAL` use authored seams. Existing UV layers require an explicit `overwrite=True` to replace. |
| Local image PBR | `mat=h.pbr_material(part,'Paint',{'base_color':'textures/paint.png','roughness':'textures/roughness.png','normal':'textures/normal.png'},uv_map='DetailUV')`; loads only existing `/data` images, connects nodes with correct color spaces, and packs them into the blend by default. |
| Extend shader | Edit `mat.node_tree.nodes` and `.links`; generated coordinates fit object bounds. Use UVs/image nodes and bake when the exported viewer must match the render. |

GLB cannot represent arbitrary Blender procedural graphs. Procedural surfaces export a base material fallback and `.blend` retains their full editable nodes. Standard image-backed Principled materials can carry textures into GLB; inspect the exported viewer, and bake complex graphs into supported image maps when needed. STL contains only triangles. Do not promise matching GLB textures without checking the result. `bpy` supports full bake/UV workflows; these helpers do not secretly bake or fetch textures.

`loft` requires the same vertex count, starting corner and winding in each ring. `sweep` uses sampled path points, not automatically fitted curves; add samples where curvature matters, and keep radius smaller than a tight bend. Repeated neighbors and reversing paths are rejected. Both return editable mesh objects and support `report`, materials, modifiers, Boolean union/difference and export. Closed topology does not prove no overlapping sections. Inspect clay views and topology before joining details to a printable body.

## Coloring, texture maps and broad Blender authoring

The helper list is a convenience layer, not a Blender capability allowlist. Existing `execute_code`/`run_blender` exposes `bpy`, `bmesh` and `mathutils`: mesh editing, vertex/color attributes, shape keys, armatures/weights, curves/hair geometry, UVs, image painting through pixel data, shader nodes, Geometry Nodes, materials, compositing and baking are available in the same offline sandbox. Create and connect node trees through `bpy.data.node_groups` and `material.node_tree`; inspect installed `bpy.types` and `bpy.ops` signatures with `blender_api`. Headless execution lacks an interactive viewport, so UI-dependent sculpt/paint operators may need a different context or data-level mesh/shape-key workflow. The sandbox's filesystem/network boundary remains in place; broad Blender authoring needs no new tool permission.

For a local texture set, use observed `/data` filenames (from imported or locally created assets), preserve the original UV layout, and create a material explicitly:

```python
# part is a mesh object from the current scene. Copy shared data before edits.
if part.data.users > 1:
    part.data = part.data.copy()
# Existing imported face/hair UVs usually should be kept, not regenerated.
uv_name = part.data.uv_layers.active.name if part.data.uv_layers.active else h.uv_unwrap(part).name
mat = h.pbr_material(part, 'Detailed paint',
    {'base_color':'textures/albedo.png', 'roughness':'textures/roughness.png',
     'metallic':'textures/metallic.png', 'normal':'textures/normal.png'},
    uv_map=uv_name, pack=True, assign=True)
```

`pbr_material` uses sRGB for base color and Non-Color for scalar/normal data. Normal maps use tangent space, matching UV coordinates, and the +Y/OpenGL convention; convert a DirectX normal map's green channel before use. An `alpha` image is a separate grayscale opacity mask; `use_color_alpha=True` instead uses the base-color image's Alpha output. Opacity is 0 transparent / 1 opaque. Both connect real shader inputs and set Blender's dithered surface method. Do not supply both forms of opacity at once. Each role loads its own image datablock, so changing a normal/roughness map's color space cannot silently alter another material's base color. `pack=True` makes the saved blend self-contained; with `pack=False`, copy texture dependencies with the deliverable.

`assign=True` assigns the new material to every face of the target mesh. For face, eye, clothing or hair regions, use `assign=False`, then assign the appended material slot only to the intended polygon indices; retain the original material slots. Existing shared mesh data is rejected by these helpers until copied. `uv_unwrap` requires OBJECT mode and visible faces, leaves vertices/topology/shape keys intact, and preserves previous UV layers unless overwrite is explicit. SMART is convenient for hard surfaces; faces and hair generally need planned seams, consistent texel density and inspection for stretching.

For physical CAD/print work, use material appearance to communicate metal, polymer, paint, ceramic or stone while modeling functional details in geometry; color/roughness/normal maps do not change STL or validate a physical material. For visual avatars, use image-backed skin base color, roughness and tangent normals with restrained subsurface controls when the target renderer supports them. Hair can use actual strand geometry or UV-mapped cards with opacity; Principled Hair BSDF is useful for Cycles studies but is not an equivalent GLB shader. Use a supported Principled material for exported meshes and inspect the actual avatar viewer. Avoid noise-based skin or hair detail that looks plausible only in one beauty render.

For avatar face/hair edits, start with `mini_task avatar_source`, which copies the current complete rigged avatar into the sandbox and returns its observed path/export instructions. Import that copy, retain the named meshes, rig rest transforms/hierarchy, weights, animations, wardrobe metadata and existing expression keys/UVs, and save a separate `/data/avatar_revision_XX/model.blend` plus source. Coordinate edits to existing shape keys; changing topology requires deliberate rig/shape-key reconstruction. Work on copied mesh/material datablocks where sharing would affect other parts. Inspect front/side/rear and close face/hair views plus representative animated poses. `avatar_stage` stores and structurally checks a complete embedded GLB revision; `avatar_activate` is the separate activation step and the original avatar remains recoverable. A material or geometry helper never modifies the live avatar by itself. Structural acceptance does not establish appearance, deformation quality, hair clearance or reference fidelity.

## Start from a generated mesh

Required supplied CAD parts or unit cells take precedence. Image generation and generated meshes must not replace those physical source geometries; import them at their measured dimensions and build around/repeat them. The scaling advice below applies to generated meshes, not dimensioned user STLs.

When a design project has a reviewed isolated subject image, `design_generate_mesh(project)` (a design tool outside this sandbox) can create a Hunyuan3D-2.1 starting mesh from that one image and copy its GLB and STL into /data. The returned vm_files and `design_list` meshes give the paths. The mesh is untextured and its unseen sides are the model's guesses, so treat it as the first revision to inspect and develop, not a finished design. Bring it into the project scene as one editable object:

```python
import bpy, json
import harley_blender as h
h.clear(); h.units('mm')  # or h.reopen('my_design/model.blend') to add it to an existing scene
body = h.import_mesh('imports/<sha256>/<project>-<mesh_id>.glb', 'body', longest_side=120)  # GLB path from vm_files
h.smooth(body)
print(json.dumps({'faces': len(body.data.polygons), 'dimensions': [round(v, 2) for v in body.dimensions]}))
h.save('my_design/model.blend')
```

- Give `longest_side` in scene units (millimetres after `units('mm')`); without it a generated GLB arrives at its file size (about 2 m, so about 2000 mm in a mm scene) and an STL at about 2 units, so always pass it. `import_mesh` joins the imported parts, bakes their transforms, centres X/Y and puts the lowest point at z=0 (`center=False`/`ground=False` keep the original placement). The source file is never changed.
- Render and compare it with the target views before building on it. If the overall shape is wrong, regenerate with another seed, guidance, steps or octree_resolution, or improve the isolated image, rather than patching a poor base.
- Keep the generated proportions: scale evenly with `longest_side` or `h.fit(obj, longest=...)`, never one axis at a time (stretching distorts the shape), and measure after import; `h.fit(obj, dimensions=...)` is only for an intentional proportion change.
- Several bodies: the result's `parts` lists them by size. A pair or set gives one large part per item, so `left, right = h.split_parts(body, 'shoe')[:2]` makes one object each (largest first, origins at their centres); then size each item, for example `h.fit(left, longest=240)`, because `longest_side` on import measured the whole group. Refine one and mirror or copy it, or keep each. Delete tiny leftover pieces.
- Clean-up: `h.decimate(obj, 20000)` reduces a heavy mesh to about that many triangles; `h.remesh(obj, voxel_size)` rebuilds one closed surface before Booleans or printing (detail smaller than the voxel is lost, so compare renders afterwards).
- Combine with modelled parts: `h.align(part, body, x='center', y='max', z='above', offset=(0, 0, -2))` places by bounding boxes (`min`, `center`, `max`, `above`, `below`, or None per axis); `h.boolean(body, cutter, 'UNION')` or `'DIFFERENCE'`; `h.join([body, part], 'assembly')`; `h.fit(obj, longest=80)` or `h.fit(obj, dimensions=(None, 40, None))`.
- Replace a poor object with a better generated or modelled one: `h.replace(old, new, keep_old=True)` moves `new` to the old object's centre, gives it the old name and materials, and keeps the old one hidden as `<name>_previous` for comparison.
- Save each development step as a new scene revision and render it with the same camera rig, as described below.
- `h.generated_meshes(project)` lists the generated GLBs in /data/imports, newest first. `import_mesh` reads mesh files only (.glb, .gltf, .obj, .stl); a saved `.blend` is a scene, so reopen it with `h.reopen(path)` instead, and import the original GLB rather than a re-exported STL. `h.stl(name, objects)` and `h.glb(name, objects)` take the /data output path first; a single object also works.

## Build from generated parts (preferred for multi-part designs)

For a design made of distinct parts (an outfit's shirt and trousers, a shoe's upper, sole and heel, a lamp's shade and base), generating each part separately gives cleaner meshes than one image of the whole: Hunyuan3D meshes everything in its image, and a separate image per part keeps each part whole and isolated. Direct modelling and mesh editing stay available and combine freely with this.

1. Declare the parts once: `design_update components=[{name, description, longest_mm, slot, attach}]` (slot top/bottom for clothing, none otherwise; attach says where it joins). `design_list` shows each part's images, mesh and next step.
2. Per part: `design_generate_component(project, component, prompt)` makes an isolated image of that part alone, then `design_review` checks it (component_framing).
3. `design_generate_mesh project batch=[names]` meshes every reviewed part in one GPU handoff (`component=<name>` does one). Each result lists its GLB path.
4. Assemble in Blender with one plan, then inspect, save and render:

```python
import bpy, json
import harley_blender as h
h.clear()
report = h.assemble({'units': 'mm', 'parts': [
    {'name': 'upper', 'mesh': 'imports/<sha>/<project>-mesh-<id>.glb', 'longest': 262},
    {'name': 'sole', 'mesh': 'imports/<sha>/<project>-mesh-<id>.glb', 'longest': 270,
     'attach': {'to': 'upper', 'side': 'bottom', 'gap': -2}},          # sink 2 mm into the upper
    {'name': 'upper_r', 'mirror': {'of': 'upper', 'axis': 'x'}, 'offset': [-120, 0, 0]}]})
print(json.dumps({k: report[k] for k in ('parts', 'contacts', 'warnings')}))
h.save('my_design/assembly_v1.blend')
```

- Each part: `mesh` (a GLB/OBJ/STL path, `longest` = its real longest side in scene units), `object` (an existing scene object) or `mirror` (a mirrored copy of an earlier part). `up: 'x'` turns a part generated lying on its side upright; `rotate_deg: [x, y, z]` turns it about its centre. `attach` puts it against `top`, `bottom`, `front` (-Y), `back`, `+x` or `-x` of an earlier part (negative `gap` embeds it); `location` puts its bottom centre at a point.
- The report gives each part's size and position, `contact` results for each attachment (gap, intersecting) and warnings such as a floating part. Bounding boxes touching is not surfaces touching: adjust `gap`/`offset` and check again.
- The same helpers work alone: `h.orient(obj, rotate_deg, up)`, `h.attach(part, target, side, gap, offset)`, `h.contact(a, b)`. Refine any part with the usual tools, or regenerate just that part's image and mesh.

## Dress Harley's avatar with a designed outfit

Clothing goes on Harley's real rigged avatar so it moves with her and can be installed as her designed outfit. First run the mini_task operation `wardrobe_source` once; it copies the current avatar to /data/imports/<sha>/harley-reference.glb. Then, with the shirt and trousers meshes from the part workflow (slots top and bottom):

```python
import json
import harley_blender as h
h.clear()
report = h.assemble({'parts': [
        {'name': 'shirt', 'mesh': 'imports/<sha>/<project>-mesh-<id>.glb'},
        {'name': 'trousers', 'mesh': 'imports/<sha>/<project>-mesh-<id>.glb'}],
    'outfit': {'garments': [{'part': 'shirt', 'slot': 'top', 'color': [.55, .7, .6]},
                            {'part': 'trousers', 'slot': 'bottom', 'length': .95}],
               'pose_check': True, 'export': 'my_outfit/outfit_v1.glb'}})
print(json.dumps({k: report.get(k) for k in ('parts', 'pose_check', 'export', 'warnings')}))
h.save('my_outfit/outfit_v1.blend')
```

- For a design project, `design_followthrough` and `design_list` quality carry `assemble_plan`: each part bound to its own generated GLB, with a colour sampled from its approved image. Pass it to `h.assemble` after `h.clear()`. If a render shows a garment in the wrong slot, rebuild from the plan instead of editing that scene.
- `import_avatar()` (done by an outfit plan) imports the rig and body in metres and rest pose and hides the built-in outfits. Never rename or edit the rig or its bones; the live avatar binds garments by bone name. `h.body_region('top')['levels']` gives neck, shoulder, elbow, wrist, waist, hip, knee and ankle heights.
- For an existing generated mesh, reopen its saved scene with the execution call's `scene_input`/`expected_scene_sha256` before editing. Import the observed `wardrobe_source` avatar once with `h.import_avatar(path)`. Use `h.outfit_status([candidate], avatar)` and `h.body_region(slot, avatar)` to inspect actual units, body dimensions, rig and skin bindings. A full-outfit generated solid is neither a fitted garment nor automatically a usable top/bottom; inspect and prepare its parts/openings before selecting fitting slots. Do not invent avatar dimensions or equate a `435`-unit mesh with a measured avatar fit. Changing `units('m')` alone does not rescale existing geometry; the fitting helper explicitly places a copy against the measured body region.
- `fit_garment(garment, slot, length=..., top=..., method='auto')` fits a copy and retains the imported source unchanged for comparison. Distances are metres; give `length` for cropped/short/long garments and `top` for the intended anchor. **Auto chooses `preserve` for dimensional meshes and `conform` for flat panels.** Preserve keeps source vertices/faces, silhouette and tailoring, changing only small local collisions; it does not weld, cut caps, smooth detail away or pull loose cloth onto the skin. `max_displacement` defaults to the smaller of 0.04 m and 5% of the placed longest dimension. Deep overlaps remain reported for an explicit placement or mesh repair; increasing this value can distort the garment. Preserving a closed mesh does not automatically create sleeve/neck/leg openings or remove mannequin remnants.
- Explicit `method='conform'` reconstructs from the body's surface: appropriate for flat outlines or deliberately skin-tight designs, but it can erase a dimensional garment's shape/details. Explicit `method='wrap'` retains more source shape but **welds, deletes deeply buried faces and smooths**, so it can remove detail or make holes. These are choices, not automatic fallbacks after preserve reports an issue. Assembly garment entries accept `method` and `max_displacement` too.
- Read `obj['fit_report']`: source object/file identity, selected method, placed versus fitted surface hashes/dimensions, topology preservation, moved/unresolved vertex counts, coverage and warnings. Surface measurements precede thickness (which may add faces). None of these certify visual quality. Render the retained source and fitted result from matching views, preserve each saved revision, and review the actual garment silhouette, openings, pleats and waist separation. `assemble` returns actual mesh paths/hashes and fitting methods in `assembly_inputs` and saves them in the scene's `pandora_assembly_inputs` property; this is recorded provenance to cross-check, not a trusted verification or completion claim.
- `pose_check` plays idle and walk and reports skin poking through close-fitting fabric per garment; render the worst frame (`render_views` on the rig, body and garments) to judge loose fabric too. Refit with more clearance, a different length or the other method when it shows.
- `h.outfit_status([fitted], avatar)` reports whether the actual body/rig, metre units, top/bottom slot and positive bone weights are present before pose checking. It changes nothing and does not certify fit. Preserve both avatar and source, then save a new `.blend` with the dressed avatar, render it from framed matching views, check movement and export; an isolated garment preview or material change is not fitting evidence.
- `export_outfit(name, garments)` writes a clothing-only GLB (garments plus the rig, no body, hair or animations) and checks it as the installer will. Use its `path` and `sha256` with the mini_task operation `wardrobe_install`, then `change_outfit` with designed for the installed pieces, and look at the live avatar in idle and walk. Built-in outfits remain available to switch back.

`h.scene_identity()` and fixed inspection/preview receipts report actual armatures, positive bone-weight bindings and source-file associations. A generated `body_1` or skin material is not the original avatar. Editable source tags cannot prove identity or unchanged anatomy; missing reference evidence calls for `wardrobe_source`/`import_avatar`, not sculpting a replacement face/body. Preserve the real reference and judge clothing appearance independently.

## Reconstruct a detailed reference through revisions

Translate the actual concept into a short list of visible features: silhouette/proportions, large masses and voids, repeated structure, joinery/trim and material accents. Associate each feature with named scene objects and one view that can reveal it. Establish a consistent front direction (the default here looks from negative Y). A feature that changes silhouette, casts a significant shadow, forms an opening or must survive STL export needs actual geometry. Shader noise is surface appearance, not a substitute for arches, masonry joints, roof layers, braces or recessed panels.

Build in passes. First compare primary proportions; then add openings and structural details; then surface details and materials. Keep features parameterized and named, and retain the preceding saved revision. Inspect existing parts before editing them:

```python
import bpy, json
import harley_blender as h
h.reopen('my_design/model.blend')
print(json.dumps(h.describe(limit=30)))  # follow next_offset for more objects
part = bpy.data.objects['Body']
print(json.dumps(h.describe([part])))  # evaluated bounds, parent, materials, modifier stack
```

This small construction example demonstrates actual pointed trim and a tapered crown; adapt their dimensions and placement to the observed reference rather than substituting the example for the requested design:

```python
import harley_blender as h
h.clear(); h.units('mm')
body = h.box('Body', (24,20,31), (0,0,18.5))
crown = h.loft('Crown', [
    [(x*r,y*r,z) for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))]
    for r,z in ((14,34),(14,37),(9,42),(2,55))])
parts = [body,crown]
for x in (-7,0,7):
    path = [(x-2.6,-10.5,9),(x-2.6,-10.5,22),(x-2,-10.5,25),
            (x,-10.5,28),(x+2,-10.5,25),(x+2.6,-10.5,22),(x+2.6,-10.5,9)]
    rib = h.sweep('Pointed trim '+str(x), path, radius=.8, sides=12)
    parts.append(rib)
h.studio(parts,width=480,height=360)
review = h.render_views('revision_01/clay',parts,clay=True,samples=16)
print(review)
h.save('revision_01/model.blend')
```

This is a multi-object modeling example, not a joined manufactured solid. To add continuous material use `h.boolean(body,rib,'UNION')` for an intersecting detail and remove the consumed object from `parts`. To make a recess/opening use a cutter extending fully into/through the body with `DIFFERENCE`. Verify connected components, closedness and the resulting visible shape. Do not repeatedly union disjoint objects and assume a connected part.

`render_views` keeps the legacy hero/front/right/top default. Use `views=h.CANONICAL_VIEWS` for front/back/left/right/top/hero; add `bottom:(0,0,-1)` when useful and ensure staging does not obscure the underside. Custom names/directions are supported, with at most twelve views. Labels normalize to lowercase, start with a letter, and use at most 32 letters/digits/hyphens/underscores; normalized duplicates are rejected. Capture dimensions are 1–8192 pixels to match the image importer. Every call writes actual PNGs, a contact sheet ordered left-to-right/top-to-bottom, and versioned `review.json` (`source: pandora.render_views`). The manifest records each PNG's SHA-256, camera and conservative bounding-box framing coverage. These are rendered observations, not scores or invented views of unseen reference geometry.

The first call returns `camera_rig` and `camera_rig_sha256`. Preserve that rig for a project and pass it back on later revisions: it fixes camera location, rotation, orthographic scale, near/far clips, target and pixel resolution. A reused rig does **not** refit to changed geometry; `framing.overflow` and `framing.depth_clipped` report when the saved framing no longer contains the evaluated bounds. Explicitly choose a new rig if the design genuinely needs new framing, and keep the old comparison lineage. Reuse requires the same scene coordinate-unit scale. Different initial views fit their own projected bounds, so pixel sizes are not necessarily a shared scale across views; matching view names in a reused rig are directly comparable across revisions.

The function uses existing lighting and deterministic CPU Cycles, then restores the prior camera, render settings, selection, material override and visibility even if rendering fails. It does not save a `.blend`; save the revision explicitly. To prove the images came from a saved revision, run a separate Blender script using `render_saved_views`:

```python
import json, harley_blender as h
first = h.render_saved_views('revision_01/model.blend', 'revision_01/views',
    views=h.CANONICAL_VIEWS, width=480, height=360, samples=12, clay=True)
# After independently saving the next actual scene revision:
later = h.render_saved_views('revision_02/model.blend', 'revision_02/views',
    camera_rig=first['camera_rig'], samples=12, clay=True)
print(json.dumps(later))
```

`render_saved_views` reopens the existing `/data` blend with embedded scripts disabled and selects all non-staging meshes by default; `object_names=['Body','Trim']` selects an exact saved subset. It replaces Blender's in-memory scene, so save intentional edits first. It never saves or overwrites the source blend and records its before/after SHA-256 in `source_scene`; a source change during rendering rejects the manifest. Output symlinks and output aliases to the saved scene are rejected before rendering. Camera, source hash, actual PNG hashes and view order can then be imported as one design-review set. Keep lighting/material choices consistent when comparing shape, and compare actual modeled details against the chosen reference instead of equating a successful render with a good design.

For a detail, frame a subset: `h.render_views('revision_01/trim_detail',[rib],views={'front':(0,-1,0),'angle':(1,-2,.6)},clay=True,isolate=True,width=640,height=480,samples=24)`. `isolate=True` temporarily hides other design geometry and keeps staging. Default `isolate=False` keeps the rest of the assembly visible, allowing fit/intersection review. Default `clay=False` retains actual materials; `clay=True` removes shader appearance from the review so modeled details are easier to distinguish. These previews contain geometry evidence, not a similarity score.

Inspect the rendered views alongside the specific concept image, record which features are satisfied or still missing, and revise the relevant named objects. Use the saved original reference during every comparison; a new generated image is another concept, not evidence that the mesh improved. Re-render after geometry changes. A nonflat image, high polygon count or successful export alone does not establish reference fidelity.

## Presentation, animation and delivery

```python
parts = [part]
h.studio(parts,width=1280,height=960)  # fitted camera, scale-aware key/fill/rim and ground
h.bundle('my_design',parts,source=__file__,width=1280,height=960,samples=64,
         expected_dimensions={part.name:(80,50,20)},require_watertight=True)
```

`studio` is optional. `h.camera(location=(4,-6,3),target=(0,0,0),lens=50)` and `h.area('Key',(2,-4,5),watts=700,size=4)` let you light freely. `h.frame(parts,direction=(1,-1.5,1),width=1280,height=960,margin=1.22)` fits only your supplied objects; keep the same aspect when rendering. `h.bounds(parts)` returns evaluated world bounds. For engineering review, use an orthographic top/side/front view as well as the hero shot.

`h.render('my_design/detail.png',1280,960,64)` uses CPU Cycles, deterministic sampling and OpenImageDenoise. Quality settings are parameters, not a maximum. Default is 960x720 at 32 samples. Use smaller/fewer samples while iterating and larger/more samples when needed. `denoise=False` is available; if the CPU build explicitly lacks denoising, the helper reports the failure and retries without it. Actual denoising use is in the bundle report. Choose execution timeout for the requested quality or omit it when the runner permits; do not treat a slow render as a reason to claim it finished.

`h.keyframe(part,'location',[(1,(0,0,0)),(48,(0,0,20))])` animates properties. Set scene.frame_end and inspect evaluated frames. Full armatures, vertex groups, pose bones, shape keys, physics and Geometry Nodes are available through bpy. Return actual intermediate frame renders when demonstrating motion.

Save with `h.save('my_design/model.blend')`; reopen with `h.reopen(...)` (scripts disabled). Export only the product with `h.glb('my_design/model.glb',parts)` or `h.stl('my_design/model.stl',parts)`. `bundle` performs these, saves the final render settings in the blend, copies the supplied source and helper, and creates the local review page. Copy any additional source modules/data dependencies alongside them explicitly.

## Verify the result independently

For routine revision capture, `h.save_review_bundle('project/r02.blend', 'project/review02', objects)`
saves a new scene, records geometry measurements, reopens that saved scene with scripts disabled,
and renders comparable views in one sandbox execution. Set up lighting first. For later revisions,
pass `camera_rig=previous_capture['camera_rig']` to keep cameras fixed. New scene and empty review
paths preserve earlier work. `bundle.json` holds full measurements; the returned receipt includes
source hashes, render paths, failures and the reusable rig. Reopening invalidates old `bpy` references,
so call this after authoring. Geometry warnings stay visible; capture is not approval of the design.
The same script can call `assemble` (fit, bind, pose-check and optional clothing export), then this
capture helper. Harley still chooses the design and whether an edit is needed.

Run a second saved Blender script, reopen the delivered project, then assert requirements:

```python
import bpy, json
import harley_blender as h
h.reopen('organizer/model.blend')
part=bpy.data.objects['Three compartment tray']
result=h.report([part],expected_dimensions={part.name:(180,110,28)},require_watertight=True)
assert result['ok'], result['errors']
assert result['objects'][0]['components']==1
assert result['objects'][0]['materials']==['Satin mineral green']
preview=h.image_report('organizer/preview.png')
assert preview['width']==1280 and preview['height']==960 and preview['nonflat']
print(json.dumps({'geometry':result,'image':preview}))
```

`report` measures evaluated geometry including modifiers: world dimensions, vertices/triangles, boundary/nonmanifold edges, inconsistent orientation, degenerate faces, inverted triangulation, connected components, volume, materials and modifiers. `image_report` reads pixels and reports sampled luminance variation. A nonflat image may still be an incorrect or unattractive design: inspect it visually and compare the brief. The bundle JSON and hashes are model-executed evidence; the outside executor's receipt establishes execution and persistence.

These checks do not prove freedom from self-intersections, minimum wall thickness, strength, assembly tolerances or printer suitability. Blender creates polygon meshes here, not a boundary-representation CAD model or STEP solid. Supply source plus mesh honestly; a STEP requirement needs an actual CAD kernel/export workflow and independent solid validation.

## Physical parts and native CAD

`h.print_envelope(parts,margin_mm=5)` converts evaluated bounds to millimeters and checks the owner's original Centauri Carbon 256 mm cube. The planning allowance includes brim/support headroom: default 5 mm leaves 246×246×251 mm. Choose the actual required allowance and confirm it in the slicer. `bundle(...,print_margin_mm=5)` records both combined and per-object dimensions; check each physical part separately, since an assembled display can exceed the bed. This does not certify orientation, support feasibility or plate packing. Separate and label larger components, design alignment/joinery and clearance deliberately, then measure the resulting parts again.

For actual STEP solids, use `mini_task` `cad_help`, write a CadQuery script and run it with `run_python`. The `harley_cad` helper exports native CAD solids, reopens STEP to compare dimensions and volume, and can cut larger geometry into component solids. Keep the native STEP and parameter source, then import its STL into Blender for sculptural additions or a rendered material study. STL import: `bpy.ops.wm.stl_import(filepath='/data/your_part/part.stl')`; set scene units consistently in millimeters and inspect the imported dimensions. For original cosplay, tabletop terrain/miniatures, dimensioned mechanical parts and furniture-kit connectors, consult the print workshop context and match the evidence to the object's use.

## Implementation references

The observation/edit/re-render workflow is also used by the open-source [MCP for Blender project](https://github.com/ahujasid/mcp-for-blender), whose [MIT license](https://github.com/ahujasid/mcp-for-blender/blob/main/LICENSE) permits reuse. Its scene/object inspection and multi-angle views are useful design references. These helpers are implemented locally with the installed Blender API; no upstream server, add-on, telemetry, socket, asset download or remote generation integration is installed or required. `blender_api` exposes the actual available API documentation for this sandbox.

[Blender MCP Local](https://github.com/Fir3st/blender-mcp) is another reference for dedicated mesh, curve, modifier, geometry-audit and checkpoint tools; its documented scope excludes telemetry and external asset services. Neither project is a dependency or a security certification for this implementation. Evaluated geometry follows Blender's [dependency-graph API](https://docs.blender.org/api/4.3/bpy.types.Depsgraph.html); the integration probes exercise the installed Blender version directly.

UV and texture behavior follows the installed [UV operator API](https://docs.blender.org/api/4.3/bpy.ops.uv.html) and Blender's [tangent normal-map guidance](https://docs.blender.org/manual/en/4.3/render/shader_nodes/vector/normal_map.html). The integration probe checks preserved shape keys/UVs, connected shader inputs, distinct color/data image interpretations, packed-image persistence and rejection of texture paths outside `/data`.
