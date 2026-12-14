# Practical workflows

These are prompts to try, not demonstrations of completed agent work. Use a compatible local model and install the sandbox before asking it to execute Python, Blender or document tools. Start with one deliverable and inspect it before expanding the project.

## Build a small tool

> Create a Python command-line tool named temperature.py that converts Celsius to Fahrenheit. Save the source and a short usage guide in the workspace. Run it with 0, 100 and -40 degrees Celsius, then report the actual outputs and saved paths. Work offline.

Open **VM Files → Source code · /work** to inspect the script and **Artifacts · /data** for exported outputs. The three answers should be **32, 212 and -40**. Ask for the execution result if the agent only reports that it wrote the code.

Once that works, extend the same project with input validation or a small graphical interface. Use **Queue update** to add a clarification while a normal task is running; it is picked up at a decision boundary.

## Turn data into a workbook and report

Attach a small CSV with **File**, then try:

> Use the attached CSV to create an editable XLSX workbook with a clean data sheet, summary formulas and a chart. Preserve the original data. Recalculate the workbook and inspect the saved results for formula errors. Make a two-page PDF explaining the summary, render it for review, and give me the saved paths. Mark missing values clearly; do not invent data.

The sandbox document tools support PDF, DOCX, XLSX and PPTX creation, inspection and page rendering. Spreadsheet calculation uses the installed office runtime. A workbook containing formulas is not necessarily a recalculated workbook: inspect its saved values as well as the formulas. For PDFs or slides, inspect rendered pages for clipping, tiny text and missing images.

You can later ask for a slide deck using the same saved data. Reusing the source is preferable to asking the model to reconstruct numbers from prose.

## Design a small CAD part

> Design a desktop organizer within an 80 × 50 × 12 mm envelope. Save an editable Blender or CAD source and an STL. Check dimensions and mesh validity, then render the saved design from useful views. If a concept image would help and image generation is available, use it as a design reference. Explain what you verified and what remains uncertain. Do not slice or send it to a printer.

Image generation is optional and separate from geometry creation. A concept image is a reference, not an STL. A successful render shows appearance, not printability.

Ask for dimensions, mesh checks and a reopen/readback of the saved files. Before slicing, provide the actual printer, nozzle and material. Review clearances, strength and fabrication assumptions yourself; mesh validation cannot establish every physical property.

For an existing part, attach the file rather than asking the agent to recreate it from a screenshot. For design iteration, ask it to compare matching camera views and save each meaningful revision.

## Research a comparison

First [enable the required sources](Connections.md). For example:

> Compare up to five compact desktop 3D printers for PLA and PETG within a $500 purchase budget. Use current, accessible sources. Save each product's price, build volume, relevant capabilities, source URL and observation date in a comparison table. Separate published specifications from your judgment. Rank them against these priorities: reliability, usable build area and total cost. Show missing evidence, uncertainty and how changing the priorities affects the ranking. Do not buy anything.

This needs more than a search-result summary. Useful output contains comparable records, evidence links, explicit criteria and uncertainty. If a source is blocked, the result should say so. An inaccessible page is not a zero price, a failed product or permission to invent its details.

The research tools can save structured records, retrieve selected pages, perform numerical comparisons and carry compact references between phases. The model still has to judge relevance and evidence quality; the tools do not prove its conclusion.

```mermaid
flowchart LR
    D[Discover candidates] --> E[Save sources and observations]
    E --> C[Compare like-for-like values]
    C --> J[Rank with explicit criteria]
    J --> V[Review uncertainty and sensitivity]
    V --> O[Report with source links]
    V -->|Missing evidence| E
```

These phases are optional reusable patterns. Ordinary tasks and ARC trials do not automatically adopt this research sequence.

## Follow and present the work

**Kanban** shows task state and receipts. **Images** collects supported saved project images. **Progress** and **Profile** open local websites built from saved project records and publication entries. The profile collection is for selected completed work; an empty collection is normal for a new agent.

The sites can show supported images, documents, tables, charts and 3D artifacts. They do not turn an unverified file into a verified result or publish anything to the internet. Change their shared theme in **Settings → Workspace**; Blueprint remains the default.

If the task stops early, inspect its last receipt before starting another project. A missing model, blocked source and failed verification need different fixes. Preserve useful saved work and ask for the next concrete step in the existing project.

[Guide home](Home.md) · [Daily controls](Using-Pandora.md) · [Harness quickstart](Harness-Quickstart.md)
