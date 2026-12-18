"""Portable schemas for local knowledge and sandboxed slicing operations."""
OPERATIONS = {
    'library': 'Search, read and maintain retained subject libraries; payload is a JSON request. Read_self libraries discovers cards. No web download or code execution.',
    'slicer_profiles': 'Discover exact installed offline slicer profiles and their compatibility; machine, filament and process profile IDs are distinct.',
    'slice_model': 'Slice saved /data geometry with explicit installed printer, nozzle, filament and process profiles; return saved G-code, resolved settings and checks. Does not send to a printer.',
    'validate_gcode': 'Inspect saved /data G-code against selected printer/filament profiles; unknown firmware actions and physical print success remain unverified.'}


def schema(operation):
    text = lambda n=4096: {'type': 'string', 'minLength': 1, 'maxLength': n}
    fields = {'operation': {'enum': [operation]}}
    required = ['operation']
    if operation == 'library':
        fields['payload'] = dict(text(200000), description='JSON object: mode search/read/import/retract. Discover existing IDs/revision first; imports require a source-cited package and expected_revision. Graph projection rebuilds automatically on startup. No arbitrary filesystem path.')
        required += ['payload']
    elif operation == 'slicer_profiles':
        fields.update(kind={'enum': ['machine', 'filament', 'process']}, query=text(300), machine=text(),
                      offset={'type': 'integer', 'minimum': 0}, limit={'type': 'integer', 'minimum': 1, 'maximum': 100})
    elif operation in {'slice_model', 'validate_gcode'}:
        fields.update(path=text(), machine_profile=text(), filament_profile=text())
        required += ['path', 'machine_profile']
        if operation == 'slice_model':
            fields.update(process_profile=text(), nozzle_mm={'type': 'number', 'exclusiveMinimum': 0, 'maximum': 5},
                          output_dir=text(), timeout_seconds={'type': 'integer', 'minimum': 0, 'maximum': 2**31-1,
                              'description': 'Legacy field, ignored. Slicing continues until exit or explicit Stop.'})
            required += ['filament_profile', 'process_profile', 'nozzle_mm']
    else:
        raise ValueError('Unknown fabrication operation.')
    return {'type': 'object', 'properties': fields, 'required': required, 'additionalProperties': False,
            'x-pandora-any-order': True}
