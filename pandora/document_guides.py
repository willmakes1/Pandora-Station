"""Searchable/paged office reference; never appended wholesale to a prompt."""
import json
try:
    from .document_templates import template_catalog, get_template
except ImportError:
    from document_templates import template_catalog, get_template

GUIDES = {
'overview': '''DOCUMENT WORKSHOP
Use these capabilities for reports, manuals, analytical workbooks, lessons, proposals and slide decks whenever they serve your current goal. No new agenda is assigned.
Discovery: document_help topic=templates gives a short catalog; topic=pdf/docx/xlsx/pptx gives only that format's contract. tool_help id=document_build gives the call schema. Read one guide when needed, retain its reference, and do not reread it on every turn.
Existing file: document_inspect gives its hash and text targets; document_help topic=editing explains targeted changes through document_edit. Preserve the original and save a new revision.
Fast path: document_template(name,path) saves a NEW /work JSON starter. Read/edit that exact source with normal workspace tools; replace all example text and data. document_build(path) creates the /data output specified by its format/output fields. Native sources, exported files, assets and inspection receipts are distinct artifacts.
Inspect current saved content with document_inspect. For spreadsheets, document_calculate(path,output) writes a NEW calculated XLSX, then inspect formulas, cached values and errors. document_render(path,output) creates PNG page previews in a NEW /data directory; review_artifact on those images supplies fallible visual feedback. Use offset/limit to inspect additional pages. Repair the source and create a new revision; never silently overwrite a reviewed output.
Routine chains may use action_sequence to build, calculate, inspect and render without another model decision between known steps. Checkpoint before interpreting output or making creative revisions. Reports are compact/paged, not a repeated copy of all source/data.
document_build is useful for common structures. For advanced custom design use execute_code with the installed Python libraries and harley_documents; keep reusable source and tests. Only the trusted document tools run LibreOffice conversion/calculation. A file exists does not mean its content, layout or calculations are correct.
All operations run locally in the existing sandbox. They do not publish websites, send messages or grant host control. No macros/external links are executed during Office conversion. Missing dependencies are reported as missing capabilities, not invented successes.''',
'editing': '''EDIT EXISTING DOCUMENTS
Call document_inspect on the existing /data file first. Save a JSON patch in /work, then call document_edit(path="edits/r2.json"). Patch fields are exactly source, source_sha256, output, edits. source/output are relative /data paths, source_sha256 is the inspected 64-digit hash, output must be NEW and use the same file extension. Example:
{"source":"report.xlsx","source_sha256":"<observed hash>","output":"report-r2.xlsx","edits":[{"op":"set_cell","sheet":"Data","cell":"A2","value":12}]}
No arbitrary code is executed. All edits succeed before the new document is published; a stale hash, wrong expected text or unsupported target fails the operation. Originals are retained. The host independently hashes/reopens output and persists the patch/source/output identities. This proves saved content can be read, not its facts, calculations or visual quality.
XLSX: {op:"set_cell",sheet:"Data",cell:"B2",formula:"=A2*2"} OR value:text/finite-number/boolean/null. Exactly one of formula/value. Cell addresses uppercase A1. Strings starting = remain literal strings unless formula is used. Existing styles, charts and unrelated package parts are retained; adding cell data does not extend an Excel Table automatically. Merged-cell interiors, grouped formulas, macros and signed packages are rejected. All workbook formula caches are invalidated because a changed input can affect other sheets. document_calculate into a further NEW revision, then inspect results and check known values.
DOCX: {op:"replace_text",paragraph:0,expected_text:"Old text",text:"New text"}. paragraph is the zero-based body-paragraph index returned by inspection, not the block/page number. For plain unmerged tables add table:0,row:0,column:0; paragraph then indexes paragraphs inside that cell. All indices zero-based. Exact expected_text guards the selected paragraph. Replacement keeps paragraph and first-run formatting; styling differences within the replaced paragraph collapse to that first style. Fields, links, drawings and merged tables require a narrower native-library edit rather than silent removal.
PPTX: {op:"replace_text",slide:1,shape_id:2,paragraph:0,expected_text:"Old title",text:"New title"}. slide is ONE-based; paragraph ZERO-based. Use shape_id and paragraph strings from inspection text_targets. Text-shape geometry and other shapes/slides remain unchanged; replaced paragraph retains first-run styling. Table/chart/embedded-content edits need native Python libraries.
PDF: {op:"select_pages",pages:[3,1,2]} extracts/reorders pages; {op:"rotate_pages",pages:[1],degrees:90} rotates clockwise by 90,180 or270. Page numbers are ONE-based and refer to the document after preceding edits. Text extraction is already available through document_inspect. Arbitrary PDF text/layout editing is not promised: edit the source document and rebuild when possible.
After editing: document_render into a NEW directory and review affected pages; calculations use document_calculate. Keep the patch, source revision and final output together for verify_project kind=document. Large edits belong in saved patch files; do not copy them repeatedly into model context.''',
'pdf': '''PDF AUTHORING
Save JSON in /work, then document_build(path). Top-level: format="pdf", output="documents/project/r1.pdf", title, optional subtitle/author/theme, sections. theme supports primary/text/muted/background hex colors, font (default sans), page_size A4 or LETTER. Sections:
heading {type:"heading",text,level:1..3}; paragraph {type:"paragraph",text}; list {type:"list",items:[text],ordered:boolean}; table {type:"table",headers:[text],rows:[[scalar]],caption?}; image {type:"image",path:"relative/data/image.png",caption?,width_inches?}; code {type:"code",text}; page_break {type:"page_break"}.
Use real local PNG/JPEG images; import observed image assets first if necessary. Plain text is escaped, not interpreted as raw HTML or executable markup. Tables paginate with headers; embedded fonts support normal Unicode text. Choose a readable hierarchy and intentional whitespace. Source page breaks, tables, images and code need visual review; no renderer can promise aesthetic quality from JSON alone.
document_inspect reads actual pages/text. document_render produces actual PNG pages; review every delivered page (page batches are supported), checking missing text, clipping, fonts, image quality and empty pages. Keep source JSON, image provenance and PDF revision together. A digital assembly guide must distinguish tested physical instructions from untested design suggestions.''',
'docx': '''EDITABLE DOCUMENTS
The DOCX spec uses the same sections/theme structure as PDF with format="docx" and output ending .docx. Headings, paragraphs, lists, tables, images, code and page breaks remain editable in Word/LibreOffice. Use this for specifications, proposals, manuals, letters and working reports.
Reopen through document_inspect to confirm text/tables. DOCX page count is unknown until rendered; do not infer it from paragraph count. document_render converts a copy with local LibreOffice and produces PDF plus PNG pages. Review that exact rendering; differences in office software/fonts can affect another user's layout.
The JSON builder covers common layouts. For advanced headers/footers/styles/sections/references, execute_code with python-docx in the sandbox and inspect/render the resulting file. Do not assume arbitrary imported Office features survive a roundtrip; verify important retained features.''',
'xlsx': r'''SMART WORKBOOKS
Save JSON in /work, then document_build(path). Every object rejects unsupported fields; ? below means optional and is NOT part of a JSON key. Keep this guide/reference rather than repeatedly loading it. Feature examples below are small JSON fragments to merge into the stated object, not standalone workbooks.
Workbook: {format:"xlsx",output:string,sheets:[sheet],title?,subject?,creator?,description?,formula_prefix?:boolean,named_ranges?:[named_range]}. Use a NEW output ending .xlsx. There must be 1..100 sheets with unique names (case insensitive), each 1..31 characters without / \ * ? : [ ].
Sheet: {name:string,data?:[[cell]],cells?:{A1:cell},start_cell?:"A1",column_widths?:{A:28},row_heights?:{"1":24},freeze_panes?:"B2",auto_filter?:"A1:D20",merged_cells?:["F1:H1"],tables?:[table],validations?:[validation],conditional_formats?:[rule],charts?:[chart],print?:print_config,show_gridlines?:boolean,tab_color?:hex}. data starts at start_cell (A1 default); cells is an ADDRESS MAP, not a list, and is applied after data. Ranges are local A1 rectangles, not whole-column B:B references. Merging must not discard populated cells.
Cell: a string/number/boolean/null, or {value?:scalar,formula?:string,number_format?:string,style?:style,comment?:string|{text:string,author?:string},hyperlink?:string}. value and formula are mutually exclusive. Explicit formulas MUST start "=". A literal string starting = remains TEXT unless workbook formula_prefix=true is deliberately set. Keep inputs separate from formulas/outputs, show units/sources/assumptions/dates, and use formulas for dependent results.
Style keys: bold/italic/wrap_text booleans; font_size 1..409; font_name; font_color/fill_color hex; horizontal left|center|right|general|fill|justify|centerContinuous|distributed; vertical top|center|bottom|justify|distributed; rotation integer 0..180; indent 0..250; border:{style?:"thin",color?:hex}. Border styles include thin,medium,thick,dashed,dotted,double,hair,dashDot,dashDotDot,mediumDashed,mediumDashDot,mediumDashDotDot,slantDashDot. Colors are six or eight hexadecimal digits WITHOUT #. Hyperlinks use http://, https://, mailto: or # workbook anchors. Column widths 0..255 use letters; row heights 0..409 use row numbers. Example complete workbook:
```json
{"format":"xlsx","output":"documents/costs-r1.xlsx","sheets":[{"name":"Costs","data":[["Item","Unit cost","Units","Total"],["Widget",12.5,2,{"formula":"=B2*C2","number_format":"$0.00"}],["Other",20,3,{"formula":"=B3*C3","number_format":"$0.00"}]],"cells":{"A1":{"value":"Item","style":{"bold":true,"fill_color":"DBEAFE"}}},"column_widths":{"A":24,"B":15,"C":12,"D":15},"freeze_panes":"B2"}]}
```

TABLES (sheet.tables). Exact fields: {name:string,range:A1_range,style?:string,show_first_column?:boolean,show_last_column?:boolean,row_stripes?:boolean,column_stripes?:boolean}. Name is a workbook-unique identifier such as CostTable, not a cell reference or a name with spaces. First row must contain unique nonempty TEXT headers. Styles: TableStyleLight1..21, TableStyleMedium1..28, TableStyleDark1..11; default TableStyleMedium2. Row stripes default true; other flags false. Example for the Costs sheet:
```json
{"tables":[{"name":"CostTable","range":"A1:D3","style":"TableStyleMedium2","row_stripes":true}]}
```

NAMED RANGES (WORKBOOK.named_ranges, not sheet). Exact fields: {name:string,reference:string}. References include an existing sheet and bounded cell/range; formulas/constants/external workbooks are unsupported here. Names are unique across tables and named ranges, without spaces or cell-reference names. Example:
```json
{"named_ranges":[{"name":"UnitCosts","reference":"'Costs'!$B$2:$B$3"}]}
```

VALIDATION (sheet.validations). Exact fields: {range:A1_range,type:string,operator?:string,formula1?:string|number,formula2?:string|number,allow_blank?:boolean,error_title?:string,error?:string,prompt_title?:string,prompt?:string,show_error?:boolean,show_prompt?:boolean}. type: whole|decimal|list|date|time|textLength|custom. Comparison operators: between|notBetween|equal|notEqual|lessThan|lessThanOrEqual|greaterThan|greaterThanOrEqual. between/notBetween require two bounds. allow_blank/show_error/show_prompt default true. list uses a quoted comma list or a range/named-range formula; custom uses a logical formula. These rules constrain spreadsheet editing, not automatically reject existing data. Examples (merge into Costs sheet; E2:E20 is a new optional input column):
```json
{"validations":[{"range":"C2:C20","type":"whole","operator":"greaterThanOrEqual","formula1":0,"allow_blank":false,"error_title":"Units","error":"Enter a nonnegative integer."},{"range":"E2:E20","type":"list","formula1":"\"Draft,Approved,Closed\"","prompt":"Choose a status."}]}
```

CHARTS (sheet.charts). Exact common fields: {type:string,anchor?:A1_cell,title?:string,x_title?:string,y_title?:string,style?:integer,width?:number,height?:number,legend?:boolean,grouping?:string}; categorical charts additionally accept data_range:A1_range,categories_range?:A1_range,titles_from_data?:boolean,from_rows?:boolean. Types: bar|column|line|area|pie|doughnut|scatter. Ranges refer to the SAME sheet. titles_from_data defaults true (include headers in data_range); categories_range normally excludes headers; from_rows defaults false. anchor defaults E2; width/height are centimeters (1..100), default 15/7.5; built-in style 1..48; legend defaults true. Pie/doughnut have no axes or grouping. Bar/column grouping: standard|clustered|stacked|percentStacked; line/area: standard|stacked|percentStacked. Example:
```json
{"charts":[{"type":"column","data_range":"D1:D3","categories_range":"A2:A3","anchor":"G2","title":"Total cost","y_title":"Dollars","legend":false,"width":16,"height":9}]}
```
Scatter charts instead REQUIRE series:[{x_range:A1_range,y_range:A1_range,title?:string}], and do not accept data_range/categories_range/titles_from_data/from_rows/grouping. Use matching numeric x/y ranges, excluding headers:
```json
{"charts":[{"type":"scatter","series":[{"x_range":"C2:C3","y_range":"D2:D3","title":"Cost vs units"}],"anchor":"G20","x_title":"Units","y_title":"Dollars"}]}
```

CONDITIONAL FORMATTING (sheet.conditional_formats). Every rule has {range:A1_range,type:string}; add ONLY fields supported by that type:
- formula: formulas:[string],style?:style,stop_if_true?:boolean. Relative formula references start at the range's top-left cell.
- cell_is: operator:string,formulas:[string] (two for between/notBetween),style?:style,stop_if_true?:boolean. Operators are the validation comparisons above. Conditional styles support font/fill/border, NOT alignment/wrap/rotation/indent.
- color_scale: colors?:[hex,hex] or [hex,hex,hex]. Two endpoints are minimum/maximum; the third color creates a middle 50th-percentile stop. Default red/yellow/green.
- data_bar: color?:hex,min?:number,max?:number,show_value?:boolean. Omit min/max for automatic endpoints; min must not exceed max. Default color 638EC6 and show_value true.
- icon_set: icon_style?:string,values?:[numbers],reverse?:boolean,show_value?:boolean. Thresholds are percentages 0..100; supply three/four/five thresholds matching the icon count. Default 3TrafficLights1 with [0,33,67]. Icon names: 3Arrows,3ArrowsGray,3Flags,3TrafficLights1,3TrafficLights2,3Signs,3Symbols,3Symbols2,4Arrows,4ArrowsGray,4RedToBlack,4Rating,4TrafficLights,5Arrows,5ArrowsGray,5Rating,5Quarters.
Examples (independent rules, merge into Costs sheet):
```json
{"conditional_formats":[{"range":"D2:D3","type":"cell_is","operator":"greaterThan","formulas":["50"],"style":{"fill_color":"FEE2E2","bold":true}},{"range":"B2:B3","type":"color_scale","colors":["FFF7ED","16A34A"]},{"range":"C2:C3","type":"data_bar","color":"2563EB","min":0},{"range":"A2:A3","type":"formula","formulas":["D2>50"],"style":{"font_color":"B91C1C"}}]}
```

PRINT CONFIG (sheet.print). Exact fields: {orientation?:"portrait"|"landscape",paper_size?:"letter"|"legal"|"a4"|"a3"|"tabloid",fit_to_width?:integer,fit_to_height?:integer,scale?:integer,area?:A1_range,repeat_rows?:"1:1",repeat_columns?:"A:B",margins?:{left?:number,right?:number,top?:number,bottom?:number,header?:number,footer?:number},center_horizontal?:boolean,center_vertical?:boolean,gridlines?:boolean,header?:{left?:string,center?:string,right?:string},footer?:{left?:string,center?:string,right?:string},row_breaks?:[integer],column_breaks?:[integer]}. Margins are inches, 0..10. Fit dimensions 0..1000 count printed pages (0=automatic); scale 10..400 is percent and cannot be combined with fit settings. Break indices are row/column numbers; header/footer text accepts Excel codes such as &P page and &N page count. Example covering the first chart:
```json
{"print":{"orientation":"landscape","paper_size":"a4","area":"A1:P20","fit_to_width":1,"fit_to_height":1,"repeat_rows":"1:1","margins":{"left":0.3,"right":0.3,"top":0.5,"bottom":0.5},"center_horizontal":true,"footer":{"center":"Page &P of &N"}}}
```

CALCULATION AND COMPACT READBACK
openpyxl writes formulas but does not evaluate them. document_build is not calculation evidence. document_calculate writes a NEW workbook using real LibreOffice calculateAll with macros/link refresh disabled. document_inspect is read-only: it does not save, recalculate or change caches. Its default response contains sheet dimensions/table/chart counts, formula/cache/error totals, named ranges and only 20 nonempty cells, ordered by sheet then row/column. Each formula cell includes formula,cached_value,cached_result_present; error details are bounded. Use offset/limit and next_offset for the needed next slice (limit 1..200); avoid dumping all data into the conversation. Inspection alone always reports calculation_verified=false because persisted caches can be stale. A successful calculation/cache check still does not prove the model's assumptions or business logic: compare known input/output cases independently. LibreOffice and Excel functions can differ; never replace unsupported calculations with invented values.
document_render produces actual print pages. Inspect print areas/scales/page breaks/cropped columns on the FINAL revision. For richer custom workbooks, execute_code can use openpyxl or xlsxwriter directly; retain reusable Python and inputs, then calculate/inspect/render. This library is an authoring engine, not an Excel GUI or unlimited formula interpreter.''',
'pptx': '''EDITABLE PRESENTATIONS
Spec: format="pptx", output, title, optional subtitle/author/theme, slides. Native deck is 16:9; omit theme.page_size. Each slide supports title,subtitle,text,bullets:[text],images:[{path,caption?}],tables:[{headers?,rows,caption?}],charts:[{type:bar|column|line|pie,title?,categories:[text],series:[{name,values:[numbers]}]}],notes,layout:title|content|two_column.
Use clear visual hierarchy and one coherent purpose per slide. Retain native editable charts/tables; use images for actual designs/renders. Notes hold presentation context without overcrowding the slide. Dense material belongs in an appendix or accompanying document. Layout selection is a starting point: a successfully saved file does not prove text fits.
Reopen with document_inspect. document_render converts the saved deck to PDF and page images in the sandbox. Review all slides for overlap, clipping, contrast, unreadable labels and misleading charts, then revise the source. Advanced custom placements/themes use python-pptx through execute_code; existing images/models can be reused without regenerating them. No PowerPoint purchase or cloud account is required for local authoring.''',
'verification': '''DOCUMENT COMPLETION
1. Keep the brief, source, revision, required outputs and source-data provenance explicit.
2. Build the real file; a plan, JSON spec, stdout message or success claim is not the deliverable.
3. Reopen the current file using document_inspect; inspect additional pages/records using next_offset.
4. For formula workbooks use document_calculate, then inspect the calculated revision and compare several known results to independently calculated values. Errors or missing caches keep work incomplete.
5. Render the exact final revision. Inspect the page/slide images with review_artifact as needed; count all pages, check actual content and visual layout. Review is fallible evidence, not guaranteed correctness.
6. Fix source, rebuild into a new path and rerun affected checks. Preserve prior useful revisions and source hashes; do not reuse stale checks after an edit.
7. Record artifact paths/hashes, checks and unresolved limitations. Existing mini_task Activity receipts enter memory through the normal harness; small pointers enable later reuse without stuffing the whole document into every prompt.
Use verify_project kind=document with required_files and real evidence_ids once available. Public release is separate from local completion. Do not include credentials or unrelated private memories in deliverables.''',
'publishing': '''REUSE IN WEBSITES AND OTHER PROJECTS
Documents belong under the existing /data workspace and may be linked from local portfolio/product pages. Create actual PDF/DOCX/XLSX/PPTX exports first. Source JSON and editable Office documents remain separate from page-image previews.
Website binary assets use the existing pandora-assets.json mapping: map a clean page-relative download name to the actual /data artifact path. Read the web gallery/asset workflow for exact mapping structure. Supported document downloads include pdf/docx/xlsx/pptx/csv/odt/ods/odp; support for serving a file does not imply a builder for every format.
Use a page image thumbnail and descriptive link, format and size. Include revision/date and limitations when relevant. Run browser_test/audit_project to verify real links/assets and verify_project for the artifact itself. Do not invent filenames or publish a draft because its link looks plausible. Local preview is not public publication.
Reusable visual assets may include generated illustrations, Blender renders, diagrams and charts. Reuse inspected originals and retain their source/license information. Never claim a generated illustration proves a CAD measurement or physical manufacturing result.''',
'python': '''ADVANCED AUTHORING AND REUSABLE SKILLS
Installed document libraries: ReportLab, python-docx, python-pptx, openpyxl, XlsxWriter (dependency), PyMuPDF; LibreOffice supplies real conversion and formula recalculation. Use importlib.metadata in sandbox code to check the installed version when an API differs.
harley_documents.build(spec, output=None, asset_root=/data) is the reusable facade; the structured document_build tool reads a persisted JSON spec first. Native library authoring through execute_code can implement richer styles/charts/tables or import existing compatible documents. Prefer small reusable functions and targeted edits to regenerating the entire program. Preserve editable Python and inputs, test ordinary/boundary data, then inspect/render actual outputs.
The ordinary code runner still blocks subprocesses and network. LibreOffice runs only through document_calculate/document_render in the dedicated tool sandbox. Do not try to evade that by shell commands or enabling macros.
Reading a library/skill does not make its output correct. Save successful techniques as reusable knowledge/skills with source version, applicability and actual test evidence. Retrieve the exact technique when needed, not the complete library on every step.''',
}


def document_help(topic='overview'):
    if topic == 'templates':
        return json.dumps({'templates': template_catalog(), 'use': 'document_template(name,path,output?) creates editable /work JSON, not a finished artifact. Replace example content before document_build.'}, ensure_ascii=False, indent=2)
    if topic.startswith('template:'):
        return json.dumps(get_template(topic.split(':', 1)[1]), ensure_ascii=False, indent=2)
    if topic not in GUIDES:
        raise ValueError('Unknown document help topic. Choose ' + ', '.join(GUIDES) + ', templates or template:<name>.')
    return GUIDES[topic]
