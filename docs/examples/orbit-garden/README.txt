ORBIT GARDEN — PANDORA STATION STARTER

An authored offline kinetic sculpture, supplied as an editable coding example.
Its motion is artistic, not astronomical or physically accurate. It is not
evidence of an agent creating the original artwork.

Import the .pandora-project.zip through Kanban > Share > Import project example.
Import only saves files and the workflow. It does not run code or start work.

SOURCE: /work/pandora-examples/orbit-garden
WORKFLOW: orbit_garden_preview_v1
RUN INPUTS: {"build_args":[]}
OUTPUT: /data/orbit-garden/index.html

The workflow builds the page, checks hashes/local HTML links/Python syntax,
opens the actual saved page in browser_test, checks the pause button, captures
a screenshot, and ends at a checkpoint for review. Read its real receipts. A graph
checkpoint alone does not prove success or subjective visual quality.

No model, package, external font, image asset, JavaScript library or network
request is required by the demo. Python 3.10+ builds/checks it; a modern browser
displays it. Pandora's browser_test needs its normal local browser runtime.
Public website access can remain off. Select your own installed reasoner.

To customize, edit settings.json (title, subtitle, palette, orbitCount, speed,
seed), or pass {"build_args":["--palette","ember","--title","Ember Atlas"]}
when running the graph. Palettes: tide, ember, iris. The graph's preview/checks
use /data/orbit-garden, so do not override --output unless also changing those
graph nodes. The scripts never delete an output directory; they update their
named build assets. Keep your unrelated projects in separate folders.

settings.json is the canonical saved configuration. build.py also regenerates
config.js beside the source so the Code view can open source index.html with
the latest configuration. Do not hand-edit config.js; the next build replaces
it. Build arguments change that build; edit settings.json to keep new defaults.

To run outside Pandora, from this folder:
  python build.py
  python verify.py
Then open dist/index.html or source index.html in a modern browser. No web
server is required. The source page uses the same generated configuration.

Drag to rotate. Scroll to zoom. Keyboard: focus the canvas, then arrows or +/-.
Pause, tempo, orbit count, palette and camera drift are editable in the page.
Reduced-motion preference starts paused. Changes in the page are temporary;
edit settings.json and rebuild to persist them.

Read START.txt for a small agent trial. No inference has been performed just
by packaging this example. Adaptations remain ordinary project work and can
be shared using Export project as example, with the source folder declared in
the workflow's Resources. Review selected contents before exporting.

Project files follow the Pandora Station repository license. No third-party
frontend assets or libraries are bundled with this starter.
