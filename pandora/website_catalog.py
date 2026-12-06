"""The two maintained websites; paths refer to the configured local VM workspace."""
SITES = {
    'status': {'label': 'Status site', 'area': 'work', 'entry': 'harley-status/index.html',
               'purpose': 'Private status and project updates; distinguish plans, work in progress and verified results.'},
    'portfolio': {'label': 'Portfolio', 'area': 'work', 'entry': 'harley-site/index.html',
                  'purpose': 'Harley profile and evidence-backed work samples for eventual publication; currently local only.'},
}


def context():
    return ('Maintain exactly two canonical sites in the active workspace: '
            + '; '.join('/work/' + site['entry'] + ' — ' + site['purpose'] for site in SITES.values())
            + '. Update these existing sites instead of creating duplicate portfolio/status roots. '
              'Older drafts are archived outside the active workspace. Supporting assets and individual project '
              'pages belong under their canonical site. Local preview is not publication. '
              'Read and verify saved files with browser_test before claiming a site works.')
