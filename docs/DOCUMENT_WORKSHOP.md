# Local document workshop

Pandora can author and reopen PDF, DOCX, XLSX and PPTX in its existing local VM. These are ordinary `mini_task` operations shared by conversation and self-assessment; they assign no new goal. No reasoning-model or ARC rule changes are needed.

## Tools

| Operation | Purpose |
| --- | --- |
| `document_help(topic, offset?, limit?)` | Paged format guides and template catalog, retrieved only when useful. |
| `document_template(name, path, output?)` | Save a new editable JSON starter in `/work`. |
| `document_build(path)` | Read the saved specification and create actual versioned `/data` files, source copy and manifest. |
| `document_inspect(path, offset?, limit?)` | Reopen saved content, counts, formulas/caches and errors. |
| `document_calculate(path, output)` | Recalculate XLSX in LibreOffice and write a new workbook. |
| `document_render(path, output, offset?, limit?)` | Convert/render actual document pages to PNG previews, with pagination. |

Normal exact edits modify the source. `action_sequence` chains deterministic operations without model calls between them; inspection/review provides a useful decision checkpoint. `review_artifact` can inspect page images. `verify_project(kind="document")` checks current saved-file evidence, including recalculation evidence for formula workbooks. It does not certify aesthetics or all numerical assumptions.

## Scope

- PDF/DOCX: headings, paragraphs, ordered/unordered lists, tables, images, code blocks, page breaks, themes; PDF fonts and table pagination.
- XLSX: multiple sheets, explicit formulas, styles, number formats, named ranges, tables, filters, validation/drop-downs, conditional formatting, charts, frozen panes, merged cells and print layouts.
- PPTX: editable slides, native tables/charts, images, text/bullets, speaker notes and several layouts.
- Twenty-six editable starters: guides, reports, specifications, proposals, case studies, workbooks and decks. Example text/data are clearly examples; Harley must replace them.
- Advanced authoring uses installed native Python libraries through the ordinary code tools, rather than requiring a tool for every individual formatting option.

## Execution and persistence

`/work` holds editable source. `/data` holds real exports, source snapshots, manifests and previews. New output paths prevent accidental overwrite of a reviewed revision. Parent-side hashes, asset identities and independent reopening distinguish execution evidence from model-authored claims. Normal Activity storage persists receipts in Harley's memory; source guides/architecture cards are retained outside project cleanup. No large document body is added to every prompt.

Documents can be local website downloads through existing `pandora-assets.json` mappings. Supported download types now include PDF/DOCX/XLSX/PPTX/CSV and OpenDocument files. Serving OpenDocument files does not imply a dedicated OpenDocument authoring spec. Local preview is not public publishing.

## Runtime

`/opt/pandora-documents` is a separate Python environment. Pinned dependencies: ReportLab 4.5.0, openpyxl 3.1.5, python-docx 1.2.0, python-pptx 1.0.2 and PyMuPDF 1.27.2.3. LibreOffice Writer/Calc/Impress and the system UNO bridge supply conversion/recalculation. Versions are recorded in `ready.json`.

The trusted document runner remains inside Bubblewrap with private temporary storage, no host mounts/network, and only local sockets for UNO. Office loading disables macros and external updates. Ordinary authored Python retains its existing process/network restrictions. Conversion timeouts concern hung converters, not agent generation or work-session limits.

Operator install/repair: `.venv/Scripts/python.exe scripts/install_document_tools.py`. `--code-only` deploys helpers when dependencies already exist. Neither restarts the app or VM. A running app sees new tool definitions on its next normal launch. The future clean installer source includes these dependencies; the previously shipped final r2 ZIP is unchanged.

## Verification limits

Writing formulas is not evaluating them; cached results must be checked after actual calculation. LibreOffice/Excel rendering and formula support can differ. Text extraction cannot detect every clipping/layout issue. Render all delivered pages/slides and inspect them. Check useful numerical cases and facts against source evidence. No model-driven creative evaluation was forced into the ongoing ARC baseline.
