"""Bind an agenda's saved draft, review and close decision to graph evidence."""
from datetime import datetime
import json
import re


def external_obligations(goal):
    # External side effects cannot be proved by saving or reading a local draft.
    # Look for requested actions, not a document mentioning these topics.
    obligations = []
    trigger = r"(?:^|[.;!?]\s*|\b(?:and|then|must|will|also|plan to|intend to)\s+)"
    positive = re.sub(r'\b(?:do not|don[’\']t|never|without)\s+(?:publish|upload|deploy|post|check|verify|inspect)\w*', '', goal, flags=re.I)
    if (re.search(trigger + r"(?:publish|upload|deploy|post)\b", positive, re.I)
            or re.search(r"\bby (?:publishing|uploading|deploying|posting)\b", positive, re.I)):
        obligations.append('Publication or deployment requires an external receipt. The idle tools save local work only.')
    if re.search(r"\b(?:check|confirm|inspect|verify)\b[^.;!?]{0,120}\b(?:on (?:the |our |my |a )?(?:live |published )?(?:site|website)|(?:live|published) (?:site|website|page)|(?:site|website)[’']s)\b", positive, re.I):
        obligations.append('Checking the published site requires a live observation. A local draft cannot establish it.')
    return obligations


def _work_words(text):
    skip = {'the', 'for', 'its', 'and', 'that', 'with', 'create', 'saved', 'draft', 'write', 'save',
            'edit', 'from', 'this', 'local', 'goal', 'review', 'new', 'existing', 'prepare', 'update'}
    return {w for w in re.findall(r'[^\W_]+', text.casefold()) if len(w) > 2 and w not in skip}


def _belongs(activity, draft, goal, revision_ids, lower_epoch):
    context = activity.get('context') or {}
    if (context.get('origin') == 'conversation'
            or activity.get('created_epoch', activity['updated_epoch']) < lower_epoch):
        return False
    bound = context.get('working_agenda_id')
    if bound and bound not in revision_ids:
        return False
    plan = activity['plan']
    if (context.get('draft_followthrough') or {}).get('draft_id') == draft.get('revises') and draft.get('revises'):
        return True
    subject = _work_words(goal)
    title_match = subject & _work_words(draft['title'])
    intent_match = subject & _work_words(plan.get('intent', ''))
    # For explicitly scoped work, a matching subject in the title or the
    # author's intent suffices. Older activities need both signals.
    if bound and re.search(r'\b(?:draft|revise|rewrite|edit|compose|write|proofread)\b', goal, re.I):
        return bool(title_match or intent_match or not subject)
    return bool(title_match and intent_match)


def followthrough_in_graph(conn, agenda, *, data_root=None):
    from .drafts import _draft
    from .memory import _rows
    from .draft_goal_review import validated_review
    if not agenda.get('text') or not agenda.get('id'):
        return None
    # A repeated save of the same reflection goal remains one work item. A
    # user edit, clear, or change of subject starts a new span.
    goal = agenda['text']
    revisions = [agenda]
    if agenda['source'] == 'reflection':
        stop = _rows(conn, 'MATCH (p:AgendaRevision) WHERE p.seq<$seq AND '
                     "(p.source<>'reflection' OR p.text<>$goal) RETURN max(p.seq) AS seq",
                     {'seq': agenda['revision'], 'goal': goal})
        lower = (stop[0]['seq'] if stop else None) or 0
        revisions = _rows(conn, 'MATCH (p:AgendaRevision) WHERE p.seq>$lower AND p.seq<=$upper '
                          'RETURN p.id AS id,p.activity_id AS activity_id,p.created_at AS created_at ORDER BY p.seq',
                          {'lower': lower, 'upper': agenda['revision']})
    if not revisions:
        return None
    first = revisions[0]
    revision_ids = {r['id'] for r in revisions}
    anchor = _rows(conn, 'MATCH (a:Activity {id:$id}) RETURN a.updated_epoch AS stamp',
                   {'id': first.get('activity_id') or ''})
    lower_epoch = anchor[0]['stamp'] if anchor else 0.0
    records = _rows(conn, "MATCH (r:Reflection),(a:Activity) WHERE r.activity_id=a.id AND "
                    "a.status='completed' AND a.updated_epoch >= $stamp AND "
                    "(r.action='write_draft' OR (r.action='read_self' AND a.payload CONTAINS $review)) "
                    'RETURN a.payload AS payload ORDER BY a.updated_epoch DESC,a.id DESC',
                    {'stamp': lower_epoch, 'review': '"draft_goal_review"'})
    drafts, reviews, parents = [], [], set()
    for row in records:
        activity = json.loads(row['payload'])
        if activity['plan']['action'] == 'read_self':
            if 'draft_goal_review' in (activity.get('result') or {}):
                reviews.append(activity)
            continue
        draft = _draft(activity)
        if not draft or not _belongs(activity, draft, goal, revision_ids, lower_epoch):
            continue
        if not anchor and datetime.fromisoformat(activity['created_at']) < datetime.fromisoformat(first['created_at']):
            continue
        drafts.append(draft)
        if draft.get('revises'):
            parents.add(draft['revises'])
    leaves = [draft for draft in drafts if draft['id'] not in parents]
    if not leaves:
        return None
    state = None
    best = 4
    for draft in leaves:
        review = None
        for activity in reviews:
            review = validated_review(activity, agenda, draft, data_root=data_root)
            if review is not None:
                break
        rank = {None: 0, 'revise': 1, 'blocked': 2, 'ready': 3}[review['verdict'] if review else None]
        if rank < best:
            best = rank
            state = {'agenda_id': agenda['id'], 'goal': goal, 'draft_id': draft['id'], 'title': draft['title'],
                     'draft_sha256': draft['sha256'], 'leaf_count': len(leaves)}
            if review:
                summary = {key: review[key] for key in ('verdict', 'required_change', 'agenda_id',
                                                        'draft_id', 'draft_sha256')}
                summary['checks'] = [
                    {'criterion': check['criterion'][:220], 'finding': check.get('effective_finding', check['finding']),
                     'assessment': check.get('effective_assessment', check['assessment'])[:220],
                     'evidence': check.get('effective_assessment', check['evidence'])[:220],
                     **({'order_evidence': check['order_evidence']} if 'order_evidence' in check else {})}
                    for check in review['checks']]
                if 'commercial_evidence' in review:
                    summary['commercial_evidence'] = review['commercial_evidence']
                state.update(review=summary, review_activity_id=activity['id'])
            if rank == 0:
                break
    unavailable = external_obligations(goal)
    if unavailable:
        state['unavailable'] = unavailable
    return state


def draft_followthrough(memory, agenda):
    if not agenda.get('id') or not agenda.get('text'):
        return None
    with memory._operation() as conn:
        from .owner_facts import catalog_root
        return followthrough_in_graph(conn, agenda, data_root=catalog_root(memory))


def require_review_for_close(conn, agenda, *, data_root=None):
    state = followthrough_in_graph(conn, agenda, data_root=data_root)
    if state and (state.get('unavailable') or (state.get('review') or {}).get('verdict') != 'ready'):
        raise ValueError('The draft agenda is still open. Review the saved revision, address its findings, '
                         'and retain any external steps until they can be verified.')
    return state
