"""Selective public-experience export; benchmark inputs never read this bridge.

Trial journals remain authoritative. Export once after a cohort, through the
existing expert-library single-writer path. All conclusions remain unverified
model claims, discoverable only by deliberate search outside benchmarks.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from . import expert_library


_PROVENANCE = frozenset({'run_id', 'episode_id', 'model_id', 'environment_id',
                         'harness_sha256', 'profile_sha256', 'protocol'})
_PUBLIC = {
    'frames': ('id', 'width', 'height', 'rgba_sha256', 'encoded_sha256'),
    'observations': ('id', 'start_id', 'frame_id', 'transition_id'),
    'transitions': ('id', 'start_id', 'decision_id', 'before_id', 'action', 'after_id'),
    'decisions': ('id', 'start_id', 'before_id', 'notes', 'notes_timing', 'source',
                  'verified', 'accepted_actions', 'first_transition_id', 'last_transition_id'),
    'beliefs': ('id', 'claim', 'status', 'support', 'counter', 'confidence', 'revision',
               'revision_id', 'source', 'verified', 'authored_in_decision', 'start_id'),
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _public(kind, row):
    return {key: deepcopy(row[key]) for key in _PUBLIC[kind] if key in row}


def capture_experience(ledger, *, provenance, journal_path):
    """Capture cited conclusions changed in this session, without pixels or scores.

    No inference, graph access, writes or semantic promotion. Earlier revisions
    and their counterevidence stay attached; unsupported notes are not promoted
    into permanent knowledge. The caller stages the result with its own quota.
    """
    from .visual_evidence import VisualEvidenceLedger
    if not isinstance(ledger, VisualEvidenceLedger):
        raise TypeError('Experience must come from a public visual evidence ledger.')
    if (not isinstance(provenance, dict) or not {'run_id', 'episode_id'} <= provenance.keys()
            or any(not isinstance(provenance.get(key), str) or not provenance[key].strip()
                   for key in ('run_id', 'episode_id'))):
        raise ValueError('Experience requires run and episode provenance.')
    source = {key: deepcopy(value) for key, value in provenance.items() if key in _PROVENANCE}
    if any(not isinstance(value, str) for value in source.values()):
        raise ValueError('Experience provenance values must be text.')
    if not isinstance(journal_path, str) or not journal_path.strip():
        raise ValueError('Experience requires its durable journal reference.')
    summary = ledger.summary()
    counts = summary['counts']
    beliefs = ledger.lookup('beliefs', limit=max(1, counts['beliefs']))['items']
    revisions = ledger.lookup('belief_revisions', limit=max(1, counts['belief_revisions']))['items']
    revisions_by_id = {}
    for row in revisions:
        revisions_by_id.setdefault(row['id'], []).append(row)
    conclusions = []
    for belief in beliefs:
        if belief.get('start_id') != summary['current_start_id']:
            continue  # Unchanged carry-over was already captured in its own episode.
        history = revisions_by_id.get(belief['id'], [])
        refs = list(dict.fromkeys(ref for row in history for key in ('support', 'counter')
                                  for ref in row.get(key, [])))
        if not refs:
            continue
        evidence, linked_frames = [], []
        for ref in refs:
            kind = next((name for name, prefix in (('frames', 'f'), ('observations', 'o'),
                                                    ('transitions', 't'), ('decisions', 'd'))
                         if ref.startswith(prefix)), None)
            if kind is None:
                raise ValueError('A conclusion cites an unsupported public evidence kind.')
            record = ledger.lookup(kind, ids=[ref])['items'][0]
            evidence.append({'kind': kind, 'record': _public(kind, record)})
            if kind == 'observations':
                linked_frames.append(record['frame_id'])
            elif kind in {'transitions', 'decisions'}:
                linked_frames.extend(record[key] for key in ('before_id', 'after_id') if key in record)
        for frame_id in dict.fromkeys(linked_frames):
            if frame_id not in refs:
                record = ledger.lookup('frames', ids=[frame_id])['items'][0]
                evidence.append({'kind': 'frames', 'record': _public('frames', record)})
        conclusions.append({'belief': _public('beliefs', belief),
                            'revisions': [_public('beliefs', row) for row in history],
                            'evidence': evidence})
    packet = {'schema_version': 1, 'provenance': source, 'journal_path': journal_path,
              'conclusions': conclusions, 'selection': {
                  'retained_beliefs': counts['beliefs'], 'exported_conclusions': len(conclusions),
                  'policy': 'Cited model conclusions changed in the current session; no automatic note promotion.'},
              'policy': {'retrieval': 'explicit_only', 'benchmark_input': False,
                         'trusted_instruction': False, 'verified': False}}
    packet['sha256'] = _hash(packet)
    return packet


def publish_experiences(packets, *, memory=None, data_root=None, budget=None):
    """Publish a finished cohort atomically/idempotently through the expert library.

    No new graph connection is opened here: import_library uses MemoryStore's
    operation owner. Package-capacity errors propagate; staged journals remain.
    """
    packets = list(packets)
    if not packets:
        return {'status': 'skipped', 'reason': 'no_conclusions', 'conclusions': 0}
    run_ids, cards, evidence, sources = set(), {}, {}, {}
    for original in packets:
        packet = deepcopy(original)
        digest = packet.pop('sha256', None)
        if digest != _hash(packet) or packet.get('schema_version') != 1:
            raise ValueError('Experience packet integrity check failed.')
        provenance = packet['provenance']
        run_ids.add(provenance['run_id'])
        if len(run_ids) != 1:
            raise ValueError('Publish one cohort at a time; provenance must not be mixed.')
        namespace = _hash({'run_id': provenance['run_id'], 'episode_id': provenance['episode_id']})[:24]
        source_id = 'journal-' + namespace
        if packet['conclusions']:
            sources[source_id] = {'id': source_id, 'title': 'Public visual experience journal', 'kind': 'document',
                'locator': packet['journal_path'],
                'excerpt': _json({'provenance': provenance, 'packet_sha256': digest,
                    'scope': 'Public records copied from the trial ledger. Conclusions are model claims, not verified facts.'})}
        for item in packet['conclusions']:
            belief = item['belief']
            identifier = 'claim-' + _hash({'namespace': namespace, 'belief_id': belief['id']})[:24]
            evidence_id = 'evidence-' + identifier.removeprefix('claim-')
            evidence[evidence_id] = {'id': evidence_id, 'title': 'Cited public records and model revisions',
                'content': _json({'public_records': item['evidence'], 'model_revisions': item['revisions'],
                                  'journal_path': packet['journal_path']}),
                'source_ids': [source_id], 'observation': 'reported'}
            withdrawn = belief['status'] in {'retired', 'contradicted'}
            claim = belief['claim']
            card = {'id': identifier, 'title': 'Visual experience ' + namespace[:8] + ' / ' + belief['id'],
                'kind': 'reference', 'summary': claim if len(claim) <= 1600 else
                    'Model-authored conclusion; retrieve the complete card and cited evidence.',
                'content': _json({'belief': belief, 'provenance': provenance,
                                  'packet_sha256': digest, 'journal_path': packet['journal_path']}),
                'domains': ['visual_experience'], 'tags': ['model-authored', 'experience'],
                'status': 'retracted' if withdrawn else 'inferred',
                'source_ids': [source_id], 'evidence_ids': [evidence_id],
                'applicability': {'retrieval': 'explicit_only', 'benchmark_input': False,
                                  'scope': 'outside_benchmark_only', 'source_episode': provenance['episode_id']}}
            if withdrawn:
                card['retraction_reason'] = 'The model marked this claim ' + belief['status'] + '; evidence and revisions are retained.'
            cards[identifier] = card
    if not cards:
        return {'status': 'skipped', 'reason': 'no_conclusions', 'conclusions': 0}
    run_id = next(iter(run_ids))
    package = {'schema_version': 1, 'library': {
        'id': 'visual-experience-' + _hash(run_id)[:24], 'name': 'Visual experience ' + run_id,
        'description': 'Unverified, evidence-linked model conclusions. Explicit retrieval outside benchmarks only.',
        'domains': ['visual_experience']}, 'sources': list(sources.values()),
        'cards': list(cards.values()), 'evidence': list(evidence.values())}
    receipt = expert_library.import_library(package, memory=memory, data_root=data_root, actor='host', budget=budget)
    return dict(receipt, status='published', conclusions=len(cards), benchmark_input=False)


class ExperienceBridge:
    """Deliberate, version-pinned reads outside benchmarks; no prompt injection.

    The default denies inbound access before touching storage. ARC runners do
    not expose this object or its reads to their model at all.
    """
    def __init__(self, *, memory=None, data_root=None, benchmark=True):
        if type(benchmark) is not bool:
            raise ValueError('Benchmark isolation must be explicit.')
        self.memory, self.data_root, self.benchmark = memory, data_root, benchmark
        self._selected_pages = {}

    def _allow_read(self):
        if self.benchmark:
            raise ValueError('External experience retrieval is disabled for benchmarks.')

    def search(self, query, *, limit=5, offset=0):
        self._allow_read()
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Choose an explicit experience query.')
        result = expert_library.search_library(query, memory=self.memory, data_root=self.data_root,
            domain='visual_experience', limit=limit, offset=offset, include_explicit_only=True)
        for row in result['rows']:
            row['snapshot_id'] = row['id'] + ':' + str(row['revision'])
        return result

    def read(self, identifier, *, offset=0, max_chars=3000):
        self._allow_read()
        if not isinstance(identifier, str) or len(identifier.split(':')) != 4:
            raise ValueError('Read a version-pinned snapshot_id returned by experience search.')
        key = (identifier, offset, max_chars)
        if key not in self._selected_pages:
            if len(self._selected_pages) >= 64:
                self._selected_pages.clear()  # Bound only the disposable read cache.
            self._selected_pages[key] = expert_library.read_library(identifier, memory=self.memory,
                data_root=self.data_root, offset=offset, max_chars=max_chars)
        return deepcopy(self._selected_pages[key])
