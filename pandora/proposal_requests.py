"""Resolve explicit proposal requests without asking a model to invent identifiers."""
from dataclasses import dataclass
import re

from .proposal_adoption import validate_proposal_adoption


_JOB = r'code-[0-9a-f]{24}'
_SKILL = r'[a-z][a-z0-9_-]{0,63}'
_VERB = r'(?:(?:test|check)(?:\s+and|,?\s+then)\s+)?(?:adopt|install|apply)'
_TARGET = (
    rf'(?:(?:the|this)\s+)?(?:ready\s+)?(?:skill\s+|code\s+)?'
    rf'(?:(?:proposal\s+|draft\s+)?(?P<job>{_JOB})(?:\s+for\s+(?P<skill>{_SKILL}))?'
    rf'|(?:proposal|draft)\s+for\s+(?P<by_skill>{_SKILL}))'
)
_COMMAND = re.compile(
    rf'(?:(?:hey\s+)?harley[, ]+)?(?:please\s+)?{_VERB}\s+{_TARGET}'
    r'(?:\s+(?:using|with) (?:its |the )?(?P<suite>captured creation cases|saved tests|original cases))?'
    r'(?:\s+(?:and |with )?expected[_ ]revision\s+(?P<revision>[0-9]{1,10}))?'
    r'(?:\s+if (?:it|the tests|they) pass(?:es)?)?', re.IGNORECASE | re.ASCII)
_PREFACE = re.compile(rf'(?:the )?(?:background |coding )?expert (?:finished|prepared) (?:a |the )?(?P<new>new )?skill (?P<skill>{_SKILL})', re.I | re.ASCII)
_REPLY = re.compile(r'(?:please )?(?:reply|respond|report)(?: briefly)?(?: with the (?:actual )?result)?', re.I)
_RESTRICTIONS = {'regenerate code', 'change tests', 'change the tests', 'run the installed skill'}
_DISCUSSION_RESTRICTIONS = {'install', 'install anything', 'test', 'run tests', 'look anything up',
                            'change anything', 'act', 'run anything'}


@dataclass(frozen=True)
class ProposalRequest:
    job: str | None
    skill: str | None
    revision: int | None
    creation: bool
    discussion: bool


def _supported_postscript(sentence):
    if _REPLY.fullmatch(sentence):
        return True
    prefix = 'do not '
    if not sentence.lower().startswith(prefix):
        return False
    items = re.split(r',\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+', sentence.lower()[len(prefix):])
    return all(item in _RESTRICTIONS for item in items)


def explicit_proposal_request(text):
    """Match a whole current request. Quoted examples and extra conditions are not commands."""
    if not isinstance(text, str) or len(text) > 1600:
        return None
    text = ' '.join(text.split())
    discussion = re.fullmatch(
        r'(?:hypothetically,?\s+)?if (?:i|we) (?:later )?(?:asked|were to ask) you to (.+?),? '
        r'what would you do\?(?:\s*this is hypothetical\.)?'
        r'(?:\s*do not (?P<restrictions>[a-z ,]+?)\s*(?: now)?\.)?', text, re.I | re.ASCII)
    if discussion:
        restrictions = discussion['restrictions']
        if restrictions and not all(item in _DISCUSSION_RESTRICTIONS for item in
                re.split(r',\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+', restrictions.lower())):
            return None
        # Only a described command is parsed; this branch never reads or writes a record.
        text = discussion[1].rstrip(',')
    sentences = re.split(r'[.!]\s+', text.rstrip('.!'))
    preface = _PREFACE.fullmatch(sentences[0]) if len(sentences) > 1 else None
    if preface:
        sentences.pop(0)
    command = _COMMAND.fullmatch(sentences[0])
    if not command or not all(_supported_postscript(s) for s in sentences[1:]):
        return None
    skill = command['skill'] or command['by_skill']
    if preface:
        if skill and skill != preface['skill']:
            return None
        skill = preface['skill']
    revision = int(command['revision']) if command['revision'] is not None else None
    creation = bool(preface and preface['new'] or (command['suite'] or '').lower() == 'captured creation cases')
    return ProposalRequest(command['job'], skill, revision, creation, bool(discussion))


def resolve_proposal_request(request, memory):
    """Return an exact call or a status for this request; never substitute a different job."""
    if request.discussion:
        return None, ('I would check the proposal against its original tests and save the exact candidate only if they pass. '
                      'A new skill uses its captured creation cases at revision 0. An update uses the installed revision and its saved regression suite.')
    job_id = request.job
    if job_id is None:
        candidates = [row['id'] for row in memory.list_code_proposals()
                      if row.get('skill_id') == request.skill and row['status'] == 'ready'
                      and row.get('kind', 'proposal') in {'creation', 'proposal'}]
        if not candidates:
            return None, f'I found no ready proposal for {request.skill}.'
        if len(candidates) > 1:
            return None, f'I found {len(candidates)} ready proposals for {request.skill}. Please specify the proposal ID.'
        job_id = candidates[0]
    row = memory.code_proposal(job_id)
    if not row or row['status'] != 'ready' or row.get('kind', 'proposal') not in {'creation', 'proposal'}:
        return None, f'I could not find a ready skill proposal with ID {job_id}.'
    if row.get('repair_owner'):
        return None, f'The repair worker manages this proposal under {row["repair_owner"]}.'
    if ((request.skill and request.skill != row['skill_id'])
            or (request.revision is not None and request.revision != row['source_revision'])
            or (request.creation and row.get('kind') != 'creation')):
        return None, 'The saved proposal does not match the requested skill or revision.'
    from .proposal_installation import current_installation
    installed = current_installation(memory, row)
    if (installed and installed.get('code_matches_proposal') is True
            and installed['revision'] > row['source_revision']):
        state = 'enabled' if installed['enabled'] else 'disabled'
        return None, (f"The exact proposed code is already installed as {row['skill_id']} "
                      f"revision {installed['revision']} ({state}). This check did not rerun its tests.")
    params = validate_proposal_adoption({'id': row['skill_id'], 'expected_revision': row['source_revision'], 'proposal_id': job_id})
    return {'action': 'adopt_skill', 'parameters': params}, None
