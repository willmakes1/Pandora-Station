"""Model/provider argument contracts. Runtime validators still own semantics.

The registry never expands enabled actions. Unstructured extension payloads
(graph patches, style groups and skill expectations) keep their dedicated
semantic validators; ordinary action fields are constrained for every adapter.
"""
from copy import deepcopy
from .workspace_registry import WORKSPACE_REGISTRY, operation_schema
from .agenda_limits import MAX_AGENDA_CHARS

S={'type':'string'}; I={'type':'integer','minimum':0}; B={'type':'boolean'}; N={'type':'number'}
O={'type':'object'}
def text(maximum=None): return dict(S,**({'maxLength':maximum} if maximum else {}))
def enum(*values): return {'type':'string','enum':list(values)}
def arr(item=S,minimum=0,maximum=16): return {'type':'array','items':item,'minItems':minimum,'maxItems':maximum}
def obj(required=None,optional=None):
    required=required or {};optional=optional or {}
    return {'type':'object','properties':dict(required,**optional),'required':list(required),'additionalProperties':False}
def variants(*rows):return {'anyOf':list(rows)}


def parameter_schema(action, *, operation=None, catalog=None, idle=False):
    from .limits_policy import limit_value
    from .self_inspection import SECTIONS
    from .avatar_commands import available_clips
    ident={'id':S,'revision':dict(I,minimum=1)}
    cases=arr(obj({'context':O,'expected':obj(optional={'text':S,'actions':arr(obj({'action':S,'parameters':O}),maximum=4)})}),1,8)
    tests=variants(obj(dict(ident,from_test=S)),obj(dict(ident,from_tests=arr(S,2,4))),obj(dict(ident,cases=cases)))
    skill={'id':S,'name':text(120),'description':text(1000),'expected_revision':I}
    schema={
      'mini_task':operation_schema(operation) if operation else variants(*(operation_schema(n) for n in WORKSPACE_REGISTRY)),
      'read_self':obj({'section':enum(*sorted(SECTIONS))},{'query':text(limit_value('query_chars')),'id':S,'offset':I,'limit':dict(I,minimum=1,maximum=10),'pointer':S,'compare_to':S,'view':enum('fields','records'),'fields':dict(arr(text(100),1,20),uniqueItems=True)}),
      'read_skill':obj(ident),'run_skill':variants(obj(ident,{'input':O}),obj(dict(ident,input_ref=S))),
      'test_skill':tests,
      'update_skill':variants(obj(dict(skill,code=text(262144)),{'from_test':S}),obj(dict(skill,steps=arr(obj({'action':S,'parameters':O}),1,4)),{'from_test':S}),
          obj({'id':S,'expected_revision':I,'edits':arr(obj({'old':S,'new':S}),1,3)},{'from_test':S}),
          obj({'id':S,'expected_revision':I,'proposal_id':S},{'from_test':S})),
      'adopt_skill':obj({'id':S,'expected_revision':I,'proposal_id':S},{'from_test':S}),
      'repair_skill':variants(obj({'operation':enum('request'),'id':S,'revision':I,'goal':S,'from_test':S}),obj({'operation':enum('inspect'),'id':S},{'offset':I}),obj({'operation':enum('status','cancel','delete'),'id':S})),
      'compare_plan':obj({'id':S,'activity_ids':arr(S,1,12)}),
      'code_assist':variants(obj({'operation':enum('create'),'id':S,'name':S,'description':S,'goal':S,'cases':cases}),
          obj({'operation':enum('compare'),'id':S,'activity_ids':arr(S,1,12)}),obj({'operation':enum('plan')},{'goal':S}),
          obj({'operation':enum('request','review'),'id':S,'revision':I,'goal':S}),obj({'operation':enum('consult'),'goal':S},{'draft_id':S}),
          obj({'operation':enum('inspect'),'id':S},{'offset':I}),obj({'operation':enum('cancel','delete'),'id':S})),
      'update_agenda':variants(obj({'text':text(limit_value('agenda_chars'))}),obj({'text':text(limit_value('agenda_chars')),'disposition':enum('choose','revise','park','abandon'),'reason':S,'evidence_ids':arr(S,maximum=16),'expected_agenda_id':S})),
      'update_knowledge':obj({'patch':obj({'types':arr(O,maximum=6),'entities':arr(O,maximum=6),'claims':arr(O,maximum=6)})}),
      'read_knowledge':obj({'query':text(limit_value('query_chars')),'limit':dict(I,minimum=1,maximum=10)}),
      'write_draft':variants(obj({'title':text(120),'text':text(limit_value('draft_text_chars'))},{'revises':S}),obj({'title':text(120),'from_skill_result':S,'source_sha256':S},{'revises':S})),
      'export_draft':obj({'id':S}),'show_image':obj({'id':S}),'remove_artifact':obj({'id':S}),
      'remove_skill':obj({'id':S,'expected_revision':I}),'remove_knowledge':obj({'kind':enum('claim','entity','type'),'id':S}),
      'generate_image':obj({'prompt':text()},{'use_references':B}),'image_draft':obj({'prompt':text()}),
      'journal':obj({'text':text(limit_value('draft_text_chars'))}),'speak':obj({'text':text(400)}),'ask_user':obj({'text':text(400)},{'options':arr(S,1,12)}),
        'wait':obj({'seconds':dict(N,minimum=1,maximum=300)}),'gesture':obj({'clip':enum(*available_clips()),'duration':dict(N,minimum=.25,maximum=2**31-1)}),
      'walk':obj({'x':dict(N,minimum=-2,maximum=2),'z':dict(N,minimum=-2,maximum=2),'duration':dict(N,minimum=.25,maximum=8)}),
      'change_outfit':variants(obj({'outfit':S}),obj({'top':S,'bottom':S})),
      'recolor_outfit':O,
      'adjust_self':obj(optional={'persona':O,'voice':O,'appearance':O}),
      'email_owner':variants(obj({'operation':enum('send'),'subject':S,'body':S},{'attachments':arr(O,maximum=8)}),obj({'operation':enum('status')},{'receipt_id':S})),
    }[action]
    schema=deepcopy(schema)
    if action == 'mini_task' and operation == 'action_sequence':
        from .operation_routes import operation_schema as selected_operation_schema
        schema = selected_operation_schema(operation)
    if idle and action=='generate_image':
        schema=obj({'prompt':text()})
    if action=='read_self' and catalog is not None:
        # Exact ID compatibility remains grounded by the existing per-section host validator.
        schema['description']='Discover IDs first; section-specific observed-ID validation applies.'
    return schema


def contract_record(action):
    from .conversation_tools import TOOL_SCHEMAS
    return {'id':action,'parameters':parameter_schema(action),'help':TOOL_SCHEMAS[action],
            'semantics':'Host validation, current permissions and runtime dependencies are authoritative.'}
