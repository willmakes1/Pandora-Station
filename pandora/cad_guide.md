# Native CAD and STEP in the configured local VM

Use `mini_task` `cad_help` for this guide (follow `next_offset` pages). `execute_code` saves and executes your complete `.py` source; `replace_lines_and_run` applies a hash-checked repair and executes it. `write` only saves; follow it with `run_script` or `run_python`. The operator-installed, read-only CadQuery environment provides OpenCascade solid geometry. Import `cadquery as cq` and optionally `harley_cad as h`. Use the full API; helpers and examples are starting points, not a restricted modeling language. No network, package installation, GUI or host command is needed inside the sandbox.

Use native CAD for dimensioned brackets, adapters, housings, connectors and assembly parts that need true STEP solids. Use Blender for sculptural miniatures, terrain, costume surfaces, materials and presentation. A Blender STL is a tessellated mesh; renaming it `.step` does not make a solid. CadQuery's STEP files preserve boundary-representation geometry, but editable parameters and construction order remain in the Python source. Both are deliverables.

## Inspect the installed API before guessing a repair

The first guide page includes `installed_api_evidence`: actual installed signatures and doc excerpts for generic export and verification entrypoints. `cadquery.exporters.export` and `cadquery.importers.importStep` are module functions; do not invent similarly named Workplane/Shape methods. `harley_cad.bundle` accepts your existing geometry and exports/checks it; `harley_cad.report` measures without exporting. Inspect their complete `cad_api` docs when needed. A missing-member runtime error can include the same host-provided evidence and inspection of the reported symbol. This evidence is documentation, not an agent-selected tool call, source repair or successful run.

`mini_task` operation `cad_api` reads an actual installed public symbol. Supply `symbol` as a dotted name rooted at `cadquery` or `harley_cad`; a class query lists its public members, and a member query returns its actual kind, signature and documentation. For example, inspect `cadquery.Workplane`, a selected `cadquery.Workplane` member, or `harley_cad.bundle`. Follow the returned character `next_call` when a page is incomplete. The result identifies the installed CadQuery version; it does not execute user source or construct geometry.

Use this inspection for missing attributes, unexpected keyword arguments, method/property confusion and unfamiliar return types. A Python typo suggestion or a nearby API name is a discovery candidate, not a behavior-preserving replacement. Inspect the actual signature and documentation, read the failing saved source, make the needed correction, and execute the corrected source. Calling a method differs from indexing a property or return value. Check return types and selector context before chaining another operation. Do not guess a modeling method from its English name. A source edit or new draft does not test an API or finish an export.

The installed helpers remain available: `harley_cad.shape`, `inspect`, `report`, `split_grid`, `output` and `bundle`. Their signatures can also be inspected with `cad_api`; they do not restrict access to the full installed CadQuery API.

## Build, export and verify

```python
import cadquery as cq
import harley_cad as h

width, depth, thickness = 80, 50, 8  # millimeters
part = (cq.Workplane('XY').box(width,depth,thickness,centered=(True,True,False))
        .faces('>Z').workplane().pushPoints([(-30,-15),(-30,15),(30,-15),(30,15)]).hole(6))
h.bundle('my_bracket',part,source=__file__,expected_dimensions=(80,50,8))
```

The bundle writes a real `.step`, `.stl`, projected `.svg`, `checks.json`, editable Python/helper files, and a local `index.html` linking the work. Each STEP is reopened through the CAD kernel and compared with the original dimensions, solid count and volume. The SVG is a geometry drawing, not a photorealistic render. Import STL into Blender for a material/lighting presentation while retaining STEP as the CAD source. STL has millimeter coordinates but no embedded unit declaration. STEP's default export unit is millimeters.

`h.recipe(directory='mounting_plate',width=80,depth=50,thickness=8,hole_diameter=6,edge=10,corner_radius=3)` demonstrates a native solid with four drilled holes and rounded outside corners. It includes an analytic volume assertion, source, exports and a STEP round trip. `h.recipe_source(...)` returns the full editable Python recipe for saving in `/work`, reading, adapting and executing. Be clear when adapting this supplied example; do not describe it as independently invented work.

Useful CadQuery operations include `.rect(...).extrude(...)`, `.circle(...).extrude(...)`, `.revolve(...)`, `.loft(...)`, `.sweep(...)`, `.cut(...)`, `.union(...)`, `.shell(...)`, `.fillet(...)`, `.chamfer(...)`, `.hole(...)`, `.cboreHole(...)`, `.cskHole(...)`, `.translate(...)` and `.rotate(...)`. Select faces/edges intentionally before feature operations. Invalid or oversized fillets may fail: revise the construction and recheck the shape instead of claiming completion.

## Measurement and printer envelope

`h.report(part,expected_dimensions=(80,50,8),expected_volume=...,expected_solids=1)` returns kernel validity, solid/face/edge counts, exact geometric volume in mm³, area in mm² and bounds in mm. Assert `result['ok']`. `h.inspect(part)` gives measurements without requirements. Sketches, wires and open shells do not pass as solids.

Print-envelope checks use the owner's original ELEGOO Centauri Carbon profile, 256×256×256 mm. The default planning allowance is 5 mm around XY edges and above Z, leaving 246×246×251 mm. This is a configurable heuristic allowance for brim/supports, not a manufacturer exclusion map. `margin_mm=8` can reserve more space; use the actual brim and support extent in the slicer. Results enumerate fitting orthogonal orientations and flag parts needing splitting or further orientation review. A fit result proves only bounding-box dimensions, not adhesion, support feasibility or strength.

`bundle` checks each named physical part separately as well as the assembly. Supply `parts={'left_bracket':left,'right_bracket':right}` for distinct parts and retain their assembly coordinates. Multiple parts fitting independently does not establish that all fit on one build plate.

```python
panel = cq.Workplane('XY').box(520,100,8,centered=(False,False,False))
parts = h.split_grid(panel)  # actually cuts CAD solids to the planning envelope
h.bundle('panel_kit',panel,parts=parts,source=__file__)
```

`split_grid` uses Boolean intersections and verifies that the sum of piece volumes matches the original. It returns named solids at their assembly coordinates. The result has flat mating faces. Design keys, dowels, fastener holes or other joinery explicitly; do not assume coincident faces make an assembly. Use `maximum_mm=(...)` to override segment bounds. Export labelled components, a bill of materials, quantities and an assembly/exploded view for kits. Validate every component again after adding connectors or clearance cuts.

## Evidence appropriate to the object

For mechanical requests, record interface measurements, clearance, material, temperature/load assumptions and a small fit coupon. For wearable accessories, record wearer dimensions, attachment and contact-edge treatment. For tabletop pieces, choose a named scale, strong fine features and stable bases; show detail views. For furniture kits, use explicit structural members, fasteners and load paths; printed connectors need prototype strength and creep evaluation.

Kernel validity, STEP re-import, dimensional envelopes and renders are digital evidence. They do not establish wall thickness, stress capacity, physical fit, successful printing, wearer comfort or customer readiness. No slicer result or printer-control action is implied. Keep original design source and all measured reports so revisions remain reproducible.

Official API references: [CadQuery quickstart](https://cadquery.readthedocs.io/en/stable/quickstart.html), [imports and exports](https://cadquery.readthedocs.io/en/stable/importexport.html), [class reference](https://cadquery.readthedocs.io/en/stable/classreference.html).
