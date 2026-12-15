"""Exact-record display pages, independent of compact research context budgets."""

RECORD_PAGE_DEFAULT_CHARS = 12000
RECORD_PAGE_MIN_CHARS = 100
RECORD_PAGE_MAX_CHARS = 48000


def record_page_schema():
    from .limits_policy import page_limit_schema
    return page_limit_schema('research_record_chars', default=RECORD_PAGE_DEFAULT_CHARS,
                             maximum=RECORD_PAGE_MAX_CHARS, minimum=RECORD_PAGE_MIN_CHARS,
                             description='Serialized-record JSON page size; requires task_id, kind and an observed record id. Collection reads use offset/limit instead. Smaller requested pages and offsets are honored; stored content is never truncated.')


def context_page_schema():
    from .limits_policy import page_limit_schema
    return page_limit_schema('research_context_chars', default=6000, maximum=48000, minimum=1000,
                             description='Working-view budget only. Full saved records stay intact; omissions are explicit.')


def read_budget(request, field, schema):
    value = request.get(field, schema.get('default'))
    if value is None and field not in request:
        return None
    if (type(value) is not int or value < schema['minimum']
            or 'maximum' in schema and value > schema['maximum']):
        raise ValueError(f'{field} must satisfy the current page size: {schema}.')
    return value
