"""Public, non-executing reconsideration of an unfinished tool selection."""
import json
import hashlib
import math

REASONS = ('missing_prerequisite', 'insufficient_evidence')
# Owner 2026-12-01: room for a full explanation (was 240 characters, and a longer one ended the turn).
DETAIL_MAX = 8000
SCHEMA = {'type':'object','properties':{
    'reason':{'type':'string','enum':list(REASONS)},
    'detail':{'type':'string','minLength':1,'maxLength':DETAIL_MAX}},
    'required':['reason','detail'],'additionalProperties':False}
# The streamed object around the detail: the reason, JSON quoting and escapes.
RAW_MAX = 4 * DETAIL_MAX


class SelectionReconsideration(Exception):
    def __init__(self, reason, detail):
        self.reason, self.detail = reason, detail
        self.action, self.operation, self.payload_mode = None, None, None
        super().__init__(detail)

    def bind(self, action, operation, *, payload_mode=None):
        self.action, self.operation, self.payload_mode = action, operation, payload_mode
        return self


def validate(value):
    from .contract_validation import validate_contract
    validate_contract(value, SCHEMA)
    if not value['detail'].strip():
        raise ValueError('Reconsideration needs a brief public explanation.')
    return dict(value)


def parse(text):
    from .reflection import _unique_object
    value = json.loads(text, object_pairs_hook=_unique_object,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON.')))
    return validate(value)


class ReconsiderationTracker:
    """A paraphrased explanation is not new execution evidence or progress."""
    def __init__(self):
        self.seen = set()
        self.observed = set()
        self.evidence_revision = None

    def observe(self, receipt, result=None):
        if not isinstance(receipt, dict):
            return
        volatile = {'activity_id','request_id','run_token','created_at','updated_at','completed_at',
                    'started_at','captured_at','timestamp','elapsed_seconds','duration_seconds',
                    'evaluated_at','request_digest','metrics'}
        def stable(value):
            if isinstance(value,dict):return {k:stable(v) for k,v in value.items() if k not in volatile}
            if isinstance(value,list):return [stable(v) for v in value]
            if value is None or isinstance(value,(str,bool,int)):return value
            if isinstance(value,float) and math.isfinite(value):return value
            return None
        observed={'receipt':stable(receipt)}
        if isinstance(result,dict):
            # The compact routing receipt may omit inspected values entirely.
            # Bind their real dispatcher result, not a model's paraphrase.
            observed['result']=stable(result.get('result',result))
        body=json.dumps(observed,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        digest=hashlib.sha256(body.encode()).hexdigest()
        if digest not in self.observed:
            self.observed.add(digest)
            self.evidence_revision=hashlib.sha256(((self.evidence_revision or '')+digest).encode()).hexdigest()

    def accept(self, choice, evidence_revision):
        key = (choice.action, choice.operation, choice.payload_mode, choice.reason,
               evidence_revision, self.evidence_revision)
        if key in self.seen:
            return False
        self.seen.add(key)
        return True


def observation(choice):
    # Assistant-role data preserves the actual user's request anchor. This is
    # not a tool receipt, new task, instruction, or claim about workspace state.
    return {'role':'assistant','content':json.dumps({
        'type':'model_reconsidered_tool_selection', 'action':choice.action,
        'operation':choice.operation, 'reason':choice.reason, 'detail':choice.detail,
        **({'payload_mode': choice.payload_mode} if choice.payload_mode is not None else {}),
        'execution_started':False,
        'scope':'Public model explanation only; no tool was called and no prerequisite was independently verified.'},
        ensure_ascii=False)}
