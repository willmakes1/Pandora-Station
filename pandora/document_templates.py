"""Operator-authored, editable starters. Example text is never project evidence."""
from copy import deepcopy


def _publication(title, topics, fmt='pdf'):
    sections = [{'type': 'paragraph', 'text': 'STARTER: replace example text with verified project content before delivery.'}]
    for heading, instruction in topics:
        sections.extend([{'type': 'heading', 'text': heading, 'level': 1},
                         {'type': 'paragraph', 'text': instruction}])
    return {'format': fmt, 'title': title, 'theme': {'primary': '#264866', 'text': '#162433',
            'muted': '#526477', 'background': '#FFFFFF', 'page_size': 'A4'}, 'sections': sections}


def _sheet(title, headers, rows, *, cells=None):
    headings = [{'value': text, 'style': {'bold': True, 'font_color': 'FFFFFF',
                'fill_color': '264866', 'wrap_text': True}} for text in headers]
    return {'format': 'xlsx', 'title': title, 'description': 'STARTER: example inputs; replace and recalculate before delivery.',
            'sheets': [{'name': 'Model', 'data': [headings, *rows], 'freeze_panes': 'A2',
                        'row_heights': {'1': 30},
                        'column_widths': {'A': 30, 'B': 20, 'C': 20, 'D': 22},
                        **({'cells': cells} if cells else {})}]}


def _deck(title, topics):
    return {'format': 'pptx', 'title': title, 'slides': [
        {'title': title, 'text': 'STARTER — replace all example content before delivery.', 'layout': 'title'},
        *[{'title': heading, 'bullets': points, 'notes': 'Use actual source evidence; remove these authoring instructions from final content.'}
          for heading, points in topics]]}


TEMPLATES = {
    'product-guide': _publication('Product user guide', [('Purpose and compatibility', 'Describe the actual product, audience, supported uses and limitations.'),
        ('Parts and preparation', 'List actual included parts, tools, dimensions and prerequisites.'),
        ('Assembly and use', 'Give numbered steps with actual renders and checks.'), ('Care and troubleshooting', 'Describe supported maintenance, failure symptoms and remedies.')]),
    'assembly-guide': _publication('Assembly instructions', [('Bill of materials', 'List observed part IDs, quantities, units and optional components.'),
        ('Assembly order', 'Explain orientation, fastening, clearances and inspection at each stage.'), ('Fit and verification', 'Separate digital checks from physical tests not yet performed.')]),
    'design-report': _publication('Design review', [('Brief and constraints', 'State the current accepted goal and measurable requirements.'),
        ('Alternatives', 'Compare actual candidate revisions with evidence and tradeoffs.'), ('Selected design', 'Include current renders, dimensions and rationale.'),
        ('Verification and remaining work', 'List exact checked files, results, gaps and next steps.')]),
    'technical-spec': _publication('Technical specification', [('Scope', 'Describe intended behavior, interfaces and exclusions.'),
        ('Requirements', 'Give requirement IDs, units, tolerances and acceptance conditions.'), ('Verification', 'Map each requirement to an actual test or an explicit pending check.')]),
    'comparison-report': _publication('Options comparison', [('Decision', 'Define audience, decision criteria and evidence sources.'),
        ('Comparison table', 'Insert a table of observed values with consistent units and source dates.'), ('Tradeoffs', 'Distinguish measurements, assumptions and preferences.')]),
    'project-report': _publication('Project progress', [('Results', 'Show completed artifacts and observed outcomes.'),
        ('Changes', 'Explain relevant changes since the prior revision.'), ('Open work', 'State current blockers, risks and planned checks without inventing completion.')]),
    'research-brief': _publication('Research brief', [('Question', 'Define the question and useful decision.'), ('Findings', 'Summarize sourced facts and distinguish inference.'),
        ('Evidence and limitations', 'Cite actual URLs/references, dates and unresolved uncertainty.')]),
    'portfolio-case-study': _publication('Project case study', [('Problem', 'Explain the concrete need.'), ('Process', 'Show actual concepts, revisions and selected results.'),
        ('Deliverables', 'Link current source files and exports.'), ('Outcome', 'Report demonstrated benefits, not invented testimonials or sales.')]),
    'proposal': _publication('Project proposal', [('Objective', 'State the proposed outcome and audience.'), ('Scope and deliverables', 'Specify editable files, exports and acceptance checks.'),
        ('Assumptions and schedule', 'Mark estimates explicitly and identify dependencies.')], 'docx'),
    'editable-manual': _publication('Editable user manual', [('Overview', 'Describe purpose and supported configuration.'), ('Instructions', 'Add ordered steps, images and troubleshooting.'),
        ('Revision history', 'Record real dates, authorship and changes.')], 'docx'),
    'meeting-notes': _publication('Meeting record', [('Context', 'Record supplied date and participants only.'), ('Decisions', 'Separate actual decisions from proposals.'),
        ('Actions and questions', 'List owners only when known; do not invent commitments.')], 'docx'),
    'requirements-document': _publication('Requirements document', [('Goals', 'Explain the problem and constraints.'), ('Requirements', 'Use stable IDs and measurable acceptance criteria.'),
        ('Interfaces and validation', 'Describe inputs, outputs, failure cases and planned verification.')], 'docx'),
    'cost-calculator': _sheet('Unit cost calculator', ['Example item', 'Quantity', 'Unit cost', 'Extended cost'],
        [['Example material', 2, 3.5, {'formula': '=B2*C2', 'number_format': '0.00'}],
         ['Example labor hours', 1, 20, {'formula': '=B3*C3', 'number_format': '0.00'}],
         ['Total', None, None, {'formula': '=SUM(D2:D3)', 'number_format': '0.00'}]]),
    'quote-estimator': _sheet('Quote estimator', ['Example input', 'Value', 'Meaning'],
        [['Cost', 100, 'Example currency units'], ['Markup fraction', 0.2, 'Example, not a negotiated price'],
         ['Estimated price', {'formula': '=B2*(1+B3)', 'number_format': '0.00'}, 'Replace inputs before use']]),
    'inventory': _sheet('Inventory', ['Example SKU', 'On hand', 'Reorder point', 'Status'],
        [['DEMO-001', 5, 10, {'formula': '=IF(B2<C2,"Reorder","OK")'}],
         ['DEMO-002', 20, 10, {'formula': '=IF(B3<C3,"Reorder","OK")'}]]),
    'scenario-analysis': _sheet('Scenario comparison', ['Example scenario', 'Units', 'Unit contribution', 'Total contribution'],
        [['Low example', 10, 5, {'formula': '=B2*C2'}], ['Base example', 20, 5, {'formula': '=B3*C3'}],
         ['High example', 30, 5, {'formula': '=B4*C4'}]]),
    'measurement-log': _sheet('Measurement log', ['Example sample', 'Measured mm', 'Target mm', 'Deviation mm'],
        [['Example A', 10.1, 10, {'formula': '=B2-C2', 'number_format': '0.000'}],
         ['Example B', 9.9, 10, {'formula': '=B3-C3', 'number_format': '0.000'}]]),
    'print-estimator': _sheet('Print material estimator', ['Example input', 'Value', 'Units'],
        [['Material mass', 50, 'g; use slicer measurement'], ['Material price', 30, 'currency/kg; use actual price'],
         ['Estimated material cost', {'formula': '=B2/1000*B3', 'number_format': '0.00'}, 'Excludes time, waste and overhead']]),
    'task-planner': _sheet('Project task planner', ['Example task', 'Estimated hours', 'Completed hours', 'Remaining hours'],
        [['Example design', 4, 1, {'formula': '=MAX(0,B2-C2)'}], ['Example verification', 2, 0, {'formula': '=MAX(0,B3-C3)'}]]),
    'results-dashboard': _sheet('Results dashboard', ['Example period', 'Completed', 'Attempted', 'Completion fraction'],
        [['Example A', 8, 10, {'formula': '=IF(C2=0,0,B2/C2)', 'number_format': '0.0%'}],
         ['Example B', 9, 12, {'formula': '=IF(C3=0,0,B3/C3)', 'number_format': '0.0%'}]]),
    'pitch-deck': _deck('Project proposal', [('Need', ['Define the real audience and problem.']), ('Solution', ['Show the actual concept and useful benefits.']),
        ('Evidence', ['Use verified prototypes, measurements or user feedback.']), ('Next step', ['State remaining work and assumptions.'])]),
    'design-review': _deck('Design review', [('Requirements', ['List constraints and acceptance criteria.']), ('Alternatives', ['Compare real candidate images and tradeoffs.']),
        ('Selected revision', ['Use current renders and dimensions.']), ('Verification', ['Show checks performed and unresolved issues.'])]),
    'progress-deck': _deck('Progress update', [('Completed', ['Show actual deliverables and results.']), ('In progress', ['State current work and evidence.']),
        ('Next', ['List dependencies and planned checks.'])]),
    'lesson-deck': _deck('Lesson', [('Learning objectives', ['State what the learner should be able to do.']), ('Explanation', ['Use an accurate concise example.']),
        ('Practice', ['Give a useful exercise.']), ('Check understanding', ['Explain how to verify the answer.'])]),
    'product-demo': _deck('Product demonstration', [('Use case', ['Describe a concrete problem.']), ('Demonstration', ['Use actual captures or renders.']),
        ('How it works', ['Explain the relevant mechanisms.']), ('Limitations and downloads', ['Link actual documentation and artifacts.'])]),
    'research-deck': _deck('Research findings', [('Question', ['State the question and evaluation method.']), ('Results', ['Use measured data and editable charts.']),
        ('Interpretation', ['Distinguish evidence from inference.']), ('Sources', ['Include real references and limitations.'])]),
}


def template_catalog(query=''):
    terms = str(query).lower().split()
    return [{'name': name, 'format': spec['format'], 'title': spec['title'], 'example_only': True}
            for name, spec in TEMPLATES.items() if all(t in (name+' '+spec['title']+' '+spec['format']).lower() for t in terms)]


def get_template(name, output=None):
    if name not in TEMPLATES:
        raise ValueError('Unknown document template; read document_help topic=templates.')
    spec = deepcopy(TEMPLATES[name])
    spec['output'] = output or f'documents/{name}/draft.{spec["format"]}'
    return spec
