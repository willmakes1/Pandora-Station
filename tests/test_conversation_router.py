import json
import threading
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock

from pandora.conversation_controller import ConversationControllerMixin
from pandora.conversation_router import routing_messages, route_instruction, validate_route, route_grammar
from pandora.conversation_tools import ConversationToolError, tool_result_message
from pandora.conversation import LocalServiceError, LocalGenerationError


class RoutedClient:
    def __init__(self, route='read_self', calls=None):
        self.route=route; self.calls=calls or ['[tool]{"action":"read_self","parameters":{"section":"tasks"}}']
        self.last_metrics={}; self.events=[]; self.finished=[]
    def stream_route(self, model, messages, cancel, actions=None):
        self.events.append(('route',messages))
        try: yield self.route
        finally: self.finished.append('route')
    def stream_tool(self, model, messages, cancel, action, *, catalog=None):
        self.events.append(('tool',action,messages))
        try:
            yield self.calls.pop(0)
            raise AssertionError('Do not wait for invented post-action prose')
        finally: self.finished.append('tool')
    def stream_reply(self, model, messages, cancel):
        self.events.append(('reply',messages))
        try: yield '[reply]323.'
        finally: self.finished.append('reply')


class ProviderRejectingClient(RoutedClient):
    supports_operation_routes = True

    def stream_tool(self, model, messages, cancel, action, *, catalog=None, operation=None):
        self.events.append(('tool', action, messages, operation))
        try:
            response = self.calls.pop(0)
            if isinstance(response, Exception):
                raise response
            yield response
        finally:
            self.finished.append('tool')


def rejected_provider_format():
    error = LocalServiceError('Rejected body must stay out of correction prompts.', failure_kind='response_format')
    error.public_response = 'REJECTED_BODY_SENTINEL'
    error.response_validation = {'category': 'invalid_json', 'phase': 'parse', 'validator': 'json',
        'line': 1, 'column': 2, 'path': ['PRIVATE_KEY_SENTINEL'], 'message': 'PRIVATE_MESSAGE_SENTINEL'}
    return error


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.host=ConversationControllerMixin(); self.host.chat_epoch=1
        self.cancel=threading.Event(); self.settings={'agent_model':'fake'}
        self.messages=[{'role':'system','content':'Persona prompt'}, {'role':'user','content':'Check the image queue.'}]
    def consume(self,client,actions=('read_self',)):
        stream=self.host._stream_conversation_choice(client,self.settings,self.messages,self.cancel,1,actions)
        text=''
        while True:
            try:text+=next(stream)
            except StopIteration as done:return text,done.value
    def test_complete_call_has_no_spoken_promise_and_closes_both_streams(self):
        client=RoutedClient()
        text,call=self.consume(client)
        self.assertEqual(text,''); self.assertEqual(call['parameters']['section'],'tasks')
        self.assertEqual(client.finished,['route','tool'])
        self.assertIn('agent_argument_seconds',client.last_metrics)

    def test_tool_prompt_respects_adapter_format_without_rewriting_user_text(self):
        self.messages[-1]['content'] = 'Explain the literal [tool] marker after checking memory.'
        for format in ('tagged', 'json'):
            with self.subTest(format=format):
                client = RoutedClient(); client.tool_argument_format = format
                _, call = self.consume(client)
                self.assertEqual(call['action'], 'read_self')
                prompt = next(row[2] for row in client.events if row[0] == 'tool')
                instruction = prompt[0]['content']
                self.assertEqual('[tool]' in instruction, format == 'tagged')
                self.assertTrue(any('[tool] marker' in str(row['content']) for row in prompt[1:]))

    def test_json_argument_format_handles_draft_and_reconsideration_contracts(self):
        for selected in ('write_draft', 'update_agenda', 'mini_task'):
            with self.subTest(selected=selected):
                prompt = routing_messages(self.messages, [selected], selected=selected,
                    tool_argument_format='json', allow_reconsider=True,
                    operation='market_research' if selected == 'mini_task' else None,
                    max_chars=100000)
                self.assertNotIn('[tool]', prompt[0]['content'])
                self.assertNotIn('[reconsider]', prompt[0]['content'])
                self.assertIn('{"reconsider":{', prompt[0]['content'])

    def test_json_action_selection_uses_one_consistent_transport_contract(self):
        from pandora.conversation_router import compact_route_instruction, repair_followup_instruction
        for builder in (route_instruction, compact_route_instruction, repair_followup_instruction):
            with self.subTest(builder=builder.__name__):
                text = builder(['read_self'], tool_argument_format='json')
                self.assertIn('Return exactly {"action":', text)
                self.assertNotIn('only its exact name', text)
                self.assertNotIn('Return exactly one enabled action name', text)
        for scoped in (False, True):
            prompt = routing_messages(self.messages, ['read_self'], tool_argument_format='json',
                                      scoped_prohibitions=scoped)
            self.assertIn('Return exactly {"action":', prompt[0]['content'])

    def test_save_receipt_triggers_completion_check_without_forcing_export(self):
        observed = {'role': 'user', 'content': '{}', '_tool_receipt': {
            'call': {'action': 'write_draft', 'parameters': {}}, 'ok': True,
            'outcome': {'status': 'draft_saved', 'draft_id': 'a'*32}}}
        routed = routing_messages(self.messages + [observed], ['read_self', 'export_draft'])
        self.assertIn('TEXT IN MEMORY ONLY', routed[0]['content'])
        self.assertIn('Hypothetical or negated', routed[0]['content'])
        ordinary = routing_messages(self.messages, ['read_self', 'export_draft'])
        self.assertNotIn('Current completion check:', ordinary[0]['content'])
    def test_reply_preserves_original_persona_context_and_cannot_dispatch(self):
        client=RoutedClient(route='reply')
        self.assertEqual(self.consume(client),('323.',None))
        self.assertEqual(client.events[-1],('reply',self.messages))
    def test_empty_tool_budget_skips_selector(self):
        client=RoutedClient()
        self.assertEqual(self.consume(client,()),('323.',None))
        self.assertEqual(client.finished,['reply'])
    def test_disabled_action_never_enters_argument_generation(self):
        client=RoutedClient(route='remove_skill')
        with self.assertRaisesRegex(ValueError,'unavailable'):self.consume(client)
        self.assertEqual(client.finished,['route'])
    def test_wrong_section_is_repaired_once_before_any_action_is_returned(self):
        client=RoutedClient(calls=['[tool]{"action":"read_self","parameters":{"section":"queue"}}',
                                  '[tool]{"action":"read_self","parameters":{"section":"tasks"}}'])
        self.assertEqual(self.consume(client)[1]['parameters']['section'],'tasks')
        retry = client.events[-1][-1]
        self.assertIn('previous arguments were rejected', retry[0]['content'])
        self.assertEqual(retry[-1], self.messages[-1])

    def test_provider_format_rejection_retries_same_operation_with_safe_diagnostic(self):
        valid = '[tool]{"action":"mini_task","parameters":{"operation":"list"}}'
        client = ProviderRejectingClient(route='vm_list', calls=[rejected_provider_format(), valid])
        text, call = self.consume(client, ('mini_task',))
        self.assertEqual(text, '')
        self.assertEqual(call['parameters']['operation'], 'list')
        self.assertEqual(client.finished, ['route', 'tool', 'tool'])
        attempts = [row for row in client.events if row[0] == 'tool']
        self.assertEqual([row[3] for row in attempts], ['list', 'list'])
        retry = attempts[1][2]
        self.assertEqual(retry[-1], self.messages[-1])
        self.assertIn('previous arguments were rejected', retry[0]['content'])
        self.assertIn('invalid_json', retry[0]['content'])
        self.assertIn('"column":2', retry[0]['content'])
        self.assertNotIn('SENTINEL', json.dumps(retry))
        self.assertNotIn('Rejected body must stay', json.dumps(retry))

    def test_provider_format_correction_is_bounded_and_invalid_calls_never_execute(self):
        wrong_operation = '[tool]{"action":"mini_task","parameters":{"operation":"list_artifacts"}}'
        for second in (rejected_provider_format(), wrong_operation):
            with self.subTest(second=type(second).__name__):
                client = ProviderRejectingClient(route='vm_list', calls=[rejected_provider_format(), second])
                with patch('pandora.conversation_controller.ConversationActions') as factory, \
                        patch('pandora.mini_task.available', return_value=True):
                    result = ''.join(self.host.stream_conversation(client, self.settings,
                        self.messages, self.cancel, 1, {}))
                factory.return_value.execute.assert_not_called()
                self.assertIn('No further tool ran', result)
                self.assertEqual(client.finished, ['route', 'tool', 'tool'])

    def test_other_provider_failures_do_not_enter_argument_correction(self):
        errors = [LocalServiceError('Transport failed'), LocalServiceError('Context full', failure_kind='context'),
            LocalServiceError('Configuration failed', failure_kind='configuration'),
            LocalGenerationError('Incomplete output', finish_reason='length', partial_text='{', recoverable=True)]
        for error in errors:
            with self.subTest(error=str(error)):
                client = ProviderRejectingClient(route='vm_list', calls=[error])
                with self.assertRaises(type(error)) as caught:
                    self.consume(client, ('mini_task',))
                self.assertIs(caught.exception, error)
                self.assertEqual(client.finished, ['route', 'tool'])

    def test_continuing_work_does_not_route_to_display_an_old_image(self):
        self.messages[-1]['content'] = 'proceed working'
        client = RoutedClient(route='reply')
        available = []
        def route(model, messages, cancel, actions):
            available.extend(actions)
            yield 'reply'
        client.stream_route = route
        with patch('pandora.conversation_controller.ConversationActions'):
            result = ''.join(self.host.stream_conversation(client, self.settings, self.messages, self.cancel, 1, {}))
        self.assertEqual(result, '323.')
        self.assertIn('read_self', available)
        self.assertNotIn('show_image', available)

    def test_work_status_question_uses_model_selected_reads_and_normal_followup(self):
        self.messages[-1]['content'] = 'what are you working on Harley?'
        client = RoutedClient()
        routes = iter(('read_self', 'reply'))
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            runner = factory.return_value
            runner.execute.return_value = {
                'status': 'completed', 'activity_id': 'status-observation',
                'result': {'pending': 1, 'running': 0}}
            def route(model, messages, cancel, actions):
                selected = next(routes)
                client.events.append(('route', messages))
                if selected == 'read_self':
                    runner.execute.assert_not_called()
                    self.assertTrue(any(row.get('content') == self.messages[-1]['content'] for row in messages))
                else:
                    runner.execute.assert_called_once()
                    self.assertTrue(any('status-observation' in row.get('content', '') for row in messages))
                yield selected
            client.stream_route = route
            answer = ''.join(self.host.stream_conversation(
                client, self.settings, self.messages, self.cancel, 1, {}))
        self.assertEqual(answer, '323.')
        self.assertEqual([event[0] for event in client.events], ['route', 'tool', 'route', 'reply'])
        plan = runner.execute.call_args.args[0]
        self.assertEqual(plan['action'], 'read_self')
        self.assertEqual(plan['intent'], 'Selected action: read_self')
        self.assertEqual(plan['parameters']['section'], 'tasks')
        runner.inspect_work_status.assert_not_called()
        self.assertNotIn('agent_work_status_snapshot', client.last_metrics)

    def test_work_status_question_can_reply_without_host_selected_memory_reads(self):
        self.messages[-1]['content'] = 'How is your work going?'
        client = RoutedClient(route='reply')
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            answer = ''.join(self.host.stream_conversation(
                client, self.settings, self.messages, self.cancel, 1, {}))
        self.assertEqual(answer, '323.')
        self.assertEqual([event[0] for event in client.events], ['route', 'reply'])
        factory.return_value.execute.assert_not_called()
        factory.return_value.inspect_work_status.assert_not_called()

    def test_website_work_keeps_general_tool_loop_and_original_request(self):
        from pandora.local_website import website_task_context
        request = 'how about you focus on improving your website'
        self.messages[-1]['content'] = request
        client = RoutedClient(route='reply')
        available = []
        def route(model, messages, cancel, actions):
            available.extend(actions)
            self.assertTrue(any(row.get('content') == request for row in messages))
            yield 'reply'
        client.stream_route = route
        with patch('pandora.conversation_controller.ConversationActions'), \
                patch('pandora.mini_task.available', return_value=True):
            reply = ''.join(self.host.stream_conversation(client,self.settings,self.messages,self.cancel,1,{}))
        self.assertEqual(reply, '323.')
        self.assertIn('mini_task', available)
        self.assertIn('relative paths for artifacts', website_task_context(request))
        self.assertEqual(website_task_context('just review your website without editing any files'), '')
    def test_tool_phase_cannot_switch_to_different_action(self):
        client=RoutedClient(calls=['[tool]{"action":"wait","parameters":{"seconds":1}}']*2)
        with self.assertRaises(ConversationToolError):self.consume(client)
    def test_interruption_after_decision_prevents_arguments_and_reply(self):
        client=RoutedClient()
        def cancelled(model,messages,cancel,actions=None):
            yield 'read_self'; cancel.set()
        client.stream_route=cancelled
        self.assertEqual(self.consume(client),('',None))
        self.assertEqual(client.events,[])
    def test_recent_evidence_kept_separate_from_persona_contract(self):
        rows=self.messages+[{'role':'user','content':json.dumps({'tool_result':{'pending':0}})}]
        built=routing_messages(rows,['read_self'])
        self.assertNotIn('Persona prompt',json.dumps(built))
        self.assertEqual(built[-2:],rows[-2:])
        self.assertNotIn('remove_skill:',route_instruction(['read_self']))
        with self.assertRaises(ValueError):validate_route('shell',['read_self'])

    def test_adoption_guidance_is_only_present_when_that_action_is_available(self):
        ordinary = route_instruction(['read_self', 'test_skill'])
        self.assertNotIn('select adopt_skill', ordinary)
        self.assertIn('Reply after retrieving the actual requested information', ordinary)
        ready = route_instruction(['read_self', 'adopt_skill', 'test_skill'])
        self.assertIn('select adopt_skill', ready)
        self.assertIn('test_skill only tests installed revisions', ready)
        self.assertIn('generating an image is different from uploading or publishing an image',
                      route_instruction(['generate_image']))

    def test_invalid_arguments_after_bounded_retry_end_without_dispatch_or_crash(self):
        client = RoutedClient(calls=['[tool]{"action":"read_self","parameters":{"section":"invented"}}']*2)
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            result = ''.join(self.host.stream_conversation(client, self.settings, self.messages, self.cancel, 1, {}))
        factory.return_value.execute.assert_not_called()
        self.assertIn('No further tool ran', result)
        self.assertEqual(client.finished.count('tool'), 2)
        self.assertIn('agent_tool_error', client.last_metrics)

    def test_later_invalid_step_preserves_verified_result_without_false_completion(self):
        client = RoutedClient()
        calls = []
        def choice(*args, **kwargs):
            calls.append(True)
            if len(calls) == 1: return {'action': 'read_self', 'parameters': {'section': 'code_jobs'}}
            raise ConversationToolError('Invalid invented arguments')
            yield  # Make this an otherwise empty generator.
        with patch.object(self.host, '_stream_conversation_choice', side_effect=choice), \
                patch('pandora.conversation_controller.ConversationActions') as factory, \
                patch('pandora.tool_outcomes.verified_skill_report', return_value='The earlier tests passed.'):
            factory.return_value.execute.return_value = {'status': 'completed', 'result': {}, 'activity_id': 'test'}
            result = ''.join(self.host.stream_conversation(client, self.settings, self.messages, self.cancel, 1, {}))
        factory.return_value.execute.assert_called_once()
        self.assertTrue(result.startswith('The earlier tests passed. '))
        self.assertIn('No further tool ran', result)

    def test_cancellation_suppresses_invalid_argument_report(self):
        client = RoutedClient()
        def choice(*args, **kwargs):
            self.cancel.set()
            raise ConversationToolError('Cancelled invalid output')
            yield
        with patch.object(self.host, '_stream_conversation_choice', side_effect=choice), \
                patch('pandora.conversation_controller.ConversationActions') as factory:
            result = ''.join(self.host.stream_conversation(client, self.settings, self.messages, self.cancel, 1, {}))
        self.assertEqual(result, '')
        factory.return_value.execute.assert_not_called()

    def test_failure_to_record_protocol_error_does_not_hide_the_original_failure(self):
        client = RoutedClient(calls=['[tool]{"action":"read_self","parameters":{"section":"invented"}}']*2)
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            factory.return_value.record_protocol_failure.side_effect = RuntimeError('Storage unavailable')
            result = ''.join(self.host.stream_conversation(client, self.settings, self.messages, self.cancel, 1, {}))
        self.assertIn('No further tool ran', result)
        self.assertEqual(client.last_metrics['agent_tool_error_recording'], 'Storage unavailable')
        factory.return_value.execute.assert_not_called()
    def test_route_uses_host_receipt_while_arguments_keep_full_retrieved_evidence(self):
        call={'action':'read_self','parameters':{'section':'tools','id':'update_skill'}}
        receipt=tool_result_message(call,{'manual':'EXAMPLE CODE; never a user request'})
        rows=self.messages+[receipt]
        self.assertNotIn('EXAMPLE CODE',json.dumps(routing_messages(rows,['read_self'])))
        self.assertIn('EXAMPLE CODE',json.dumps(routing_messages(rows,['read_self'],selected='read_self')))
        self.assertNotIn('remove_skill',route_grammar(['read_self']))
        self.assertIn('reply',route_grammar([]))
    def test_repeated_tool_request_is_not_executed_twice_or_raised_to_user(self):
        client=RoutedClient(calls=['[tool]{"action":"read_self","parameters":{"section":"tasks"}}']*2)
        choices = iter(['read_self', 'read_self', 'reply'])
        def route(model, messages, cancel, actions=None):
            client.events.append(('route', messages))
            yield next(choices)
        client.stream_route = route
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            dispatcher=factory.return_value
            dispatcher.execute.return_value={'status':'completed','result':{'pending':0},'activity_id':'test'}
            output=''.join(self.host.stream_conversation(client,self.settings,self.messages,self.cancel,1,{}))
        dispatcher.execute.assert_called_once()
        self.assertEqual(len([event for event in client.events if event[0] == 'route']), 3)
        self.assertEqual(output,'323.')
        reply_messages=client.events[-1][1]
        self.assertTrue(reply_messages[-1]['content'].endswith(self.messages[-1]['content']))
        failures=[row for row in reply_messages if (row.get('_tool_receipt') or {}).get('ok') is False]
        self.assertEqual(len(failures),1)
        self.assertIn('already attempted this turn',failures[0]['content'])

    def test_older_host_receipt_remains_compact_after_a_tool_execution(self):
        old = tool_result_message({'action': 'read_self', 'parameters': {'section': 'tools'}},
                                  {'manual': 'OLDER_DETAILED_SOURCE_NOT_FOR_SELECTOR'})
        rows = [self.messages[0], old, self.messages[1]]
        client = RoutedClient(calls=['[tool]{"action":"read_self","parameters":{"section":"tasks"}}']*2)
        choices = iter(['read_self', 'read_self', 'reply'])
        def route(model, messages, cancel, actions=None):
            client.events.append(('route', messages))
            yield next(choices)
        client.stream_route = route
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            factory.return_value.execute.return_value = {'status': 'completed', 'result': {'pending': 0}, 'activity_id': 'test'}
            ''.join(self.host.stream_conversation(client, self.settings, rows, self.cancel, 1, {}))
        routes = [event[1] for event in client.events if event[0] == 'route']
        self.assertGreaterEqual(len(routes), 2)
        for route in routes:
            self.assertNotIn('OLDER_DETAILED_SOURCE_NOT_FOR_SELECTOR', json.dumps(route))
            self.assertIn('completed_tool_observation', json.dumps(route))
        self.assertIn('OLDER_DETAILED_SOURCE_NOT_FOR_SELECTOR', str(client.events[-1]))

    def test_paged_source_is_not_truncated_a_second_time_before_reply(self):
        client = RoutedClient(calls=['[tool]{"action":"read_self","parameters":{"section":"skills","id":"known"}}']*2)
        choices = iter(['read_self', 'read_self', 'reply'])
        def route(model, messages, cancel, actions=None):
            client.events.append(('route', messages))
            yield next(choices)
        client.stream_route = route
        source = 'x'*2900 + 'FULL_SOURCE_END'
        result = {'source': 'pandora.own_memory.self_inspection', 'section': 'skills', 'offset_unit': 'characters',
                  'source_complete': True, 'next_offset': None, 'truncated': False, 'content': source}
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            factory.return_value.execute.return_value = {'status': 'completed', 'result': result, 'activity_id': 'test'}
            ''.join(self.host.stream_conversation(client, self.settings, self.messages, self.cancel, 1, {}))
        reply_messages = client.events[-1][1]
        assert 'FULL_SOURCE_END' in json.dumps(reply_messages)
        receipt = next(row['_tool_receipt'] for row in reply_messages if row.get('_tool_receipt', {}).get('inspection'))
        assert receipt['inspection']['source_complete'] is True

    def test_tool_evidence_cannot_silently_displace_the_current_request(self):
        client=RoutedClient()
        previous=tool_result_message({'action':'read_self','parameters':{'section':'state'}}, {'note':'old '*120})
        previous['_request_anchor']=True  # A stale marker must not masquerade as this request.
        messages=[self.messages[0],{'role':'user','content':'q'*3000},previous]
        with patch('pandora.conversation_controller.ConversationActions') as factory, \
                patch('pandora.conversation.conversation_budget',side_effect=[
                    {'max_chars':18000,'max_turns':12}, {'max_chars':4500,'max_turns':12}]):
            factory.return_value.execute.return_value={'status':'completed','activity_id':'x','result':{'text':'x'*1500}}
            output=''.join(self.host.stream_conversation(client,self.settings,messages,self.cancel,1,{}))
        assert 'cannot reliably continue' in output
        assert not any(event[0]=='reply' for event in client.events)
        assert factory.return_value.execute.call_count==1

    def test_request_anchor_is_internal_to_context_rebuilding(self):
        from pandora.conversation import bounded_messages
        message={'role':'user','content':'The current request.','_request_anchor':True}
        assert '_request_anchor' not in bounded_messages([message])[0]
        assert bounded_messages([message],preserve_tool_metadata=True)[0]['_request_anchor'] is True

    def test_structured_history_preserves_followups_and_current_receipts(self):
        history = [{'role':'user','content':'Use build.py for the tower.'},
                   {'role':'assistant','content':'The source is saved; it has not run.'}]
        request = {'role':'user','content':'Run it and inspect the actual output.'}
        observed = tool_result_message({'action':'mini_task','parameters':{'operation':'run_blender','path':'build.py'}},
                                      {'ok':False,'error':'Source import failed'})
        route = routing_messages([*history,request,observed],['mini_task'],structured_history=True)
        packed = next(json.loads(row['content']) for row in route if 'prior_conversation_context' in row['content'])
        assert packed['messages'] == history
        assert request['content'] in route[-1]['content']
        assert 'Source import failed' in str(route)
        assert '_routing_history_records' not in str(route)
        arguments = routing_messages([*history,request],['mini_task'],selected='mini_task',
                                     operation='execute_code',structured_history=True)
        assert arguments[1:] == [*history,request]

    def test_structured_history_keeps_newest_whole_record_when_older_wont_fit(self):
        request = {'role':'user','content':'Run that file.'}
        old = {'role':'user','content':'old '*3000}
        recent = {'role':'assistant','content':'The file is build.py; preserve this follow-up context.'}
        prompt = routing_messages([old,recent,request],['mini_task'],structured_history=True,max_chars=8000)
        assert recent['content'] in str(prompt)
        assert old['content'] not in str(prompt)
        assert prompt[-1]['content'] == request['content']

    def test_failed_test_report_cannot_be_rewritten_as_model_success(self):
        client = RoutedClient(calls=['[tool]{"action":"test_skill","parameters":{"id":"fixture","revision":1,"cases":[{"context":{},"expected":{"text":"ok"}}]}}'])
        choices = iter(['test_skill', 'reply'])
        def route(model, messages, cancel, actions=None):
            client.events.append(('route', messages))
            yield next(choices)
        client.stream_route = route
        def false_reply(*args):
            raise AssertionError('Model must not rewrite a verified terminal skill report')
            yield '[reply]All tests passed!'
        client.stream_reply = false_reply
        result = {'skill_id': 'fixture', 'revision': 1, 'passed': False, 'actions_executed': 0,
                  'cases': [{'passed': False, 'case': 1}]}
        with patch('pandora.conversation_controller.ConversationActions') as factory:
            factory.return_value.execute.return_value = {'status': 'completed', 'result': result, 'activity_id': 'a'*32}
            output = ''.join(self.host.stream_conversation(client, self.settings,
                [self.messages[0], {'role': 'user', 'content': 'Test fixture and report briefly.'}], self.cancel, 1, {}))
        assert output == '0 of 1 supplied tests passed for fixture revision 1; cases 1 failed.'
        assert client.last_metrics['agent_reply_source'] == 'verified_skill_result'

    def test_historical_test_receipt_does_not_override_a_new_explanation_request(self):
        client = RoutedClient(route='reply')
        self.messages.insert(1, {'role': 'user', 'content': 'Old failed test', '_tool_receipt': {
            'call': {'action': 'test_skill'}, 'ok': True, 'outcome': {'status': 'tests_failed'}}})
        self.assertEqual(self.consume(client), ('323.', None))
        self.assertEqual(client.finished, ['route', 'reply'])

    def test_legacy_reply_stops_before_model_can_rewrite_verified_status(self):
        closed = []
        class Legacy:
            def stream_chat(self, *args):
                try:
                    yield '[reply]All tests passed!'
                    raise AssertionError('Do not continue free-form status generation')
                finally: closed.append(True)
        output = ''.join(self.host._stream_conversation_choice(Legacy(), self.settings,
            self.messages, self.cancel, 1, ['test_skill'], terminal_report='The supplied tests failed.'))
        self.assertEqual(output, 'The supplied tests failed.')
        self.assertEqual(closed, [True])
    def test_ungrounded_identifier_is_repaired_before_returning_a_call(self):
        from pandora.memory import MemoryStore
        with tempfile.TemporaryDirectory() as folder:
            self.host.memory=MemoryStore(Path(folder)/'memory.kuzu',owned_data_root=Path(folder))
            try:
                client=RoutedClient(calls=[
                    '[tool]{"action":"read_self","parameters":{"section":"tasks","id":"invented-job"}}',
                    '[tool]{"action":"read_self","parameters":{"section":"tasks"}}'])
                text,call=self.consume(client)
                self.assertEqual(text,'')
                self.assertEqual(call['parameters']['id'],'')
                self.assertIn('not observed',str(client.events[-1]))
            finally:self.host.memory.close()

    def test_code_assist_receives_grounded_catalog_and_rejects_wrong_revision(self):
        from pandora.memory import MemoryStore
        with tempfile.TemporaryDirectory() as folder:
            self.host.memory = MemoryStore(Path(folder)/'memory.kuzu')
            try:
                self.host.memory.create_skill('example', 'Example', '', code='function run(){return {text:"ok"};}')
                seen = []
                class CoderClient(RoutedClient):
                    def stream_tool(self, model, messages, cancel, action, *, catalog=None):
                        seen.append(catalog)
                        return super().stream_tool(model, messages, cancel, action, catalog=catalog)
                calls = ['[tool]' + json.dumps({'action': 'code_assist', 'parameters': {
                    'operation': 'request', 'id': 'example', 'revision': rev, 'goal': 'Handle missing input.'}}) for rev in (2, 1)]
                client = CoderClient(route='code_assist', calls=calls)
                text, call = self.consume(client, ('code_assist', 'read_self'))
                self.assertEqual(call['parameters']['revision'], 1)
                self.assertEqual(len(seen), 2)
                self.assertTrue(all(row['skills'][0]['id'] == 'example' for row in seen))
            finally: self.host.memory.close()

    def test_empty_registry_is_not_advertised_as_executable_skills(self):
        from pandora.memory import MemoryStore
        with tempfile.TemporaryDirectory() as folder:
            self.host.memory = MemoryStore(Path(folder) / 'memory.kuzu')
            try:
                client = RoutedClient(route='reply')
                self.assertEqual(self.consume(client, ('read_self', 'run_skill', 'test_skill', 'read_skill')), ('323.', None))
                instruction = client.events[0][1][0]['content']
                self.assertNotIn('run_skill: execute', instruction)
                self.assertNotIn('test_skill: test', instruction)
                client = RoutedClient(route='run_skill')
                with self.assertRaises(ValueError): self.consume(client, ('run_skill', 'read_self'))
                self.assertEqual(client.finished, ['route'])
            finally: self.host.memory.close()

    def test_write_draft_receives_catalog_and_rejects_unobserved_parent(self):
        from pandora.memory import MemoryStore
        with tempfile.TemporaryDirectory() as folder:
            self.host.memory = MemoryStore(Path(folder) / 'memory.kuzu')
            try:
                activity = self.host.memory.create_activity({}, now=1, manual=True)
                parameters = {'title': 'Example draft', 'text': 'Example draft text.'}
                parent = self.host.memory.transition_activity(
                    activity['id'], now=1, run_token=activity['run_token'], status='completed',
                    plan={'action': 'write_draft', 'parameters': parameters}, result=parameters)
                self.messages[-1] = {'role':'user','content':'Revise draft '+parent['id']+' with the new text.'}
                seen = []
                class DraftClient(RoutedClient):
                    def stream_tool(self, model, messages, cancel, action, *, catalog=None):
                        seen.append(catalog)
                        return super().stream_tool(model, messages, cancel, action, catalog=catalog)
                calls = ['[tool]' + json.dumps({'action': 'write_draft', 'parameters': {
                    'title': 'Revised', 'text': 'New text', 'revises': identifier}})
                    for identifier in ('f'*32, parent['id'])]
                client = DraftClient(route='write_draft', calls=calls)
                text, call = self.consume(client, ('write_draft', 'read_self'))
                self.assertEqual(call['parameters']['revises'], parent['id'])
                self.assertEqual(len(seen), 2)
                self.assertTrue(all(row['drafts'][0]['id'] == parent['id'] for row in seen))
                self.assertEqual(len(self.host.memory.list_activities()), 1)  # Selection never dispatched a write.
                plain = DraftClient(route='write_draft', calls=['[tool]' + json.dumps({
                    'action': 'write_draft', 'parameters': {'title': 'New', 'text': 'An unrelated draft'}})])
                self.assertNotIn('revises', self.consume(plain, ('write_draft',))[1]['parameters'])
            finally: self.host.memory.close()

    def test_selector_does_not_receive_job_snapshot_unavailable_to_reply(self):
        catalog = {'skills': [{'id': 'saved', 'name': 'Saved', 'revision': 1, 'enabled': True}],
                   'tasks': [{'id': 'private-job-id', 'status': 'running'}]}
        route = routing_messages(self.messages, ['read_self'], catalog=catalog)
        assert 'private-job-id' not in json.dumps(route)
        assert 'saved_skill_catalog' in json.dumps(route)
        arguments = routing_messages(self.messages, ['read_self'], selected='read_self', catalog=catalog)
        assert 'private-job-id' in json.dumps(arguments)

    def test_selector_distinguishes_historical_test_results_from_current_revision(self):
        catalog = {'skills': [{'id': 'saved', 'name': 'Saved', 'revision': 2, 'enabled': True}], 'tasks': []}
        receipt = {'role': 'user', 'content': 'Old report', '_tool_receipt': {
            'outcome': {'status': 'tests_passed', 'skill_id': 'saved', 'revision': 1}}}
        routed = routing_messages([receipt], ['test_skill'], catalog=catalog)
        metadata = json.loads(routed[-1]['content'])
        assert metadata['outcome_applies_to_current_revision'] is False
        assert metadata['current_skill_revision'] == 2
        assert 'current_skill_revision' not in receipt['_tool_receipt']
        receipt['_tool_receipt']['outcome']['revision'] = 2
        assert json.loads(routing_messages([receipt], ['test_skill'], catalog=catalog)[-1]['content'])['outcome_applies_to_current_revision'] is True


if __name__=='__main__':unittest.main()
