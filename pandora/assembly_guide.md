# Real component assemblies

Use `import cadquery as cq` and `import harley_assembly as assembly` in a sandbox
Python script. This helper is for actual native solids and assemblies. It does
not invent a product, choose materials or turn a concept image into geometry.
Blender can import the exported per-part STL files for material presentation and
renders; keep the source/STEP for editable mechanical geometry.

`assembly.bundle(directory, parts, plan, source=__file__)` writes beneath `/data`.
`parts` maps each part ID to its actual local-coordinate CadQuery Workplane/Shape.
Each distinct part is exported once as a true STEP and STL; BOM quantity tells
how many to manufacture. The composed `assembly.step` contains all positioned
instances as separate solids. `exploded.svg`, `assembly.json`, `bom.csv`,
`assembly.txt` and `checks.json` describe placement, assembly and evidence.
STL coordinates and all manifest dimensions are millimeters. The part ID
`assembly` is reserved for the composed STEP file.

Plan fields:

- `name`: simple identifier.
- `parts`: records with `id`, positive integer `quantity`, `material` text,
  `process` (`fdm`, `resin` or `purchased`), optional `notes`.
- `instances`: one record per physical component, with unique `id`, `part` ID,
  `position_mm:[x,y,z]`, optional `rotation_deg:[x,y,z]` and
  `explode_mm:[x,y,z]`. Rotation is extrinsic X, then Y, then Z about the origin;
  translation follows. Exploded offsets affect the exploded preview only.
- `interfaces`: records with unique `id`, `instances:[first,second]`, and
  `method`: `clearance_fit`, `interference_fit`, `fastener`, `adhesive` or `contact`.
  Dimensional fits require `male_mm`, `female_mm`, `male_tolerance_mm`,
  `female_tolerance_mm` and `clearance_range_mm:[minimum,maximum]`.
  These are declared linear or diametral dimensions: clearance is the **total**
  female-minus-male gap, not per-side clearance. Tolerances are symmetric ± values.
  Optional `allowed_overlap_mm3` defaults to zero and explicitly permits a known
  volume intersection for that pair; do not increase it to hide a collision.
  Optional `max_separation_mm` limits the actual whole-part minimum distance,
  catching floating components. It does not identify or measure a named local
  mating feature; separate feature-specific assertions remain necessary.
  Optional `notes` can explain a joint or uncertainty.
- `steps`: ordered records with unique `id`, `instruction` text,
  `install:[instance IDs]`, `connect:[interface IDs]`. Install each instance once;
  connect each interface once after both component instances have been installed.
- `physical_tests`: optional list of **planned**, unperformed prototype checks.

Geometry remains your responsibility. Author matching features on the actual
parts; declared sizes are not extracted from the shapes. Check the source's
feature dimensions with assertions and inspect render/section views. Worst-case
clearance is `(female-male) ± (female_tolerance+male_tolerance)`. Arithmetic
within the requested band does not establish real printed fit.

The helper checks valid solids, each FDM part's configured build envelope,
actual pairwise intersection volumes/minimum distances, BOM counts, sequence references, declared
tolerance stacks, and STEP export/re-import dimensions, solid counts and volume.
Unexpected overlaps fail before exporting component geometry. Check receipts
and rerun after edits; a JSON manifest alone is not a built assembly.

Separate material/process choices by part instead of assuming a printer can
switch between incompatible materials or print resin. Resin and purchased parts
need their own manufacturing evidence. Provide load paths, orientations,
fasteners, bond preparation, access/insertion clearances and test coupons as
appropriate. This helper does not solve insertion motion or certify material
compatibility, comfort, fatigue, durability or sale readiness. Final wearables
need physical prototypes and application-specific assessment.

For a reusable improvement, save the working helper or fixture and tests, record
source/version and run evidence, then verify a different assembly as well as the
original one. Keep exploratory candidates separate from previously working parts.
