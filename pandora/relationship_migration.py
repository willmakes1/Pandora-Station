"""Compatibility hooks for a clean installation with no inherited preferences."""
from copy import deepcopy
MIGRATION_ID = 'clean_distribution_baseline'
def sanitize_text(value):
    return value
def sanitize_value(value):
    return deepcopy(value)
def retire_saved_preferences(data_root, *, dry_run=False):
    return {'migration': MIGRATION_ID, 'dry_run': dry_run, 'files_changed': 0, 'files': []}
def retire_graph_preferences(connection):
    return {'migration': MIGRATION_ID, 'nodes_changed': 0, 'fields_changed': 0}
