"""Shared Progress/Profile presentation preferences, separate from project data."""
from copy import deepcopy


DEFAULT_WEBSITE_THEME = 'blueprint'
WEBSITE_THEMES = {
    'blueprint': {'label': 'Blueprint', 'surface': '#102640', 'panel': '#173451', 'text': '#eef6ff', 'muted': '#adc5de', 'accent': '#76bbff', 'font': 'ui-monospace, Consolas, monospace', 'style': 'Technical grid, precise tables, numbered sections and clear diagrams.'},
    'obsidian-studio': {'label': 'Obsidian Studio', 'surface': '#12151b', 'panel': '#1b2029', 'text': '#f0f0ed', 'muted': '#aab1bc', 'accent': '#ed7188', 'font': 'Arial, Helvetica, sans-serif', 'style': 'Dark studio, compact navigation and prominent featured work.'},
    'porcelain-atelier': {'label': 'Porcelain Atelier', 'surface': '#f5f0e8', 'panel': '#eae2d5', 'text': '#352e28', 'muted': '#6f6256', 'accent': '#a54c36', 'font': 'Georgia, serif', 'style': 'Warm paper, editorial typography, journal entries and case studies.'},
    'chromatic-gallery': {'label': 'Chromatic Gallery', 'surface': '#f4f1fa', 'panel': '#e8e1f3', 'text': '#2f2543', 'muted': '#6b5b80', 'accent': '#7550ab', 'font': 'Arial, Helvetica, sans-serif', 'style': 'Soft gallery, rounded surfaces and side-by-side comparisons.'},
    'archive': {'label': 'Archive', 'surface': '#f0f0e8', 'panel': '#e1e4d7', 'text': '#2d3527', 'muted': '#5e6855', 'accent': '#526e39', 'font': 'ui-monospace, Consolas, monospace', 'style': 'Catalog structure, quiet tables, indexed records and provenance.'},
    'signal': {'label': 'Signal', 'surface': '#10231d', 'panel': '#1b342b', 'text': '#e8f5ed', 'muted': '#acc8b7', 'accent': '#73dba0', 'font': 'Arial, Helvetica, sans-serif', 'style': 'Instrument panel, work lanes, event updates and deliverables.'},
    'sculpture-house': {'label': 'Sculpture House', 'surface': '#eee9df', 'panel': '#ded6c8', 'text': '#332e27', 'muted': '#6b6051', 'accent': '#936629', 'font': 'Georgia, serif', 'style': 'Warm mineral surfaces, generous composition and restrained rounded forms.'},
    'project-atlas': {'label': 'Project Atlas', 'surface': '#191a2b', 'panel': '#26283e', 'text': '#eeeeff', 'muted': '#b2b5d4', 'accent': '#b3a1fb', 'font': 'Arial, Helvetica, sans-serif', 'style': 'Connected project collections, evidence relationships and linked assets.'},
    'kinetic': {'label': 'Kinetic', 'surface': '#242318', 'panel': '#353323', 'text': '#f7f3db', 'muted': '#c6c09e', 'accent': '#e8c962', 'font': 'Arial, Helvetica, sans-serif', 'style': 'Interactive prototypes, clear demonstrations and concise iteration records.'},
    'exhibition': {'label': 'Exhibition', 'surface': '#23191f', 'panel': '#34242e', 'text': '#faedf4', 'muted': '#cbb0c1', 'accent': '#ed98c2', 'font': 'Georgia, serif', 'style': 'Exhibition typography, large features and curated supporting details.'},
}


def normalize_website_theme(value):
    return value if isinstance(value, str) and value in WEBSITE_THEMES else DEFAULT_WEBSITE_THEME


def website_theme(settings=None):
    """Return a detached theme record; never write settings or site files."""
    if settings is None:
        from .config import load_settings
        settings = load_settings()
    key = normalize_website_theme(settings.get('website_theme'))
    return {'id': key, **deepcopy(WEBSITE_THEMES[key])}


def website_theme_context(settings=None):
    theme = website_theme(settings)
    return (f"Shared Progress/Profile theme: {theme['label']}. {theme['style']} "
            f"CSS palette: surface {theme['surface']}, panel {theme['panel']}, text {theme['text']}, "
            f"secondary {theme['muted']}, accent {theme['accent']}; font {theme['font']}. "
            'Keep both sites visually matched. Choose evidence tables/charts, code demonstrations or '
            '3D/media views to suit actual content; never invent results to fill a layout. '
            'The local updater applies this palette to generated pages; legacy authored HTML stays unchanged.')
