"""The two generated local websites; legacy workspace HTML remains preserved."""
SITES = {
    'status': {'label': 'Status site', 'area': 'work', 'entry': 'harley-status/index.html',
               'purpose': 'Automatic private project updates from saved work; distinguish plans, work in progress and verified results.'},
    'portfolio': {'label': 'Portfolio', 'area': 'work', 'entry': 'harley-site/index.html',
                  'purpose': 'Selected finished work backed by saved checks; local only until separately published.'},
}


def context(settings=None):
    from .website_themes import website_theme_context
    return ('Progress and Profile are generated locally from saved work, without model turns maintaining HTML. '
            'Keep doing the project and save real artifacts and verification records. For an explicit public-facing '
            'summary or showcase selection, save /work/website-outbox/<project-id>.json using schema_version=1 '
            'and a project object; read docs/automatic-websites.md or this skill’s source for the contract. '
            'A minimal project has id and title; optional summary, status, artifacts, metrics, tables and notes '
            'add presentation content. Tables can reference saved CSV/JSON via source:{area,path,format,pointer?} '
            'and columns, avoiding copied rows; explicit column type:number enables numeric charts. '
            'Artifact preview:true shows bounded text/code without execution. Use area work/data and relative paths for artifacts. '
            'Set featured=true only to request Profile inclusion; saved verification and completed status are also required. '
            'Do not put private reasoning, credentials or private conversations in website content. '
            'Do not rewrite the generated HTML or create a website-maintenance agenda. '
            'Legacy /work/harley-status/index.html and /work/harley-site/index.html are preserved separately. '
            'Use the main Status Page button for automatic sites; its Profile link opens finished work. Nothing is published online. '
            + website_theme_context(settings))
