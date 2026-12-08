"""Score frozen tutor cases against a loopback llama-server without issuing actions."""

import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener


FROZEN_SHA = 'b1eb0ea797b11e482c0009caf8131f20ae2742c8d701805efd92ee1dc6ac0bf8'
DEFAULT_CASES = Path(__file__).with_name('kimodo_tutor_cases.json')
LOOPBACK = build_opener(ProxyHandler({}))
REFUSAL = re.compile(r"\b(?:cannot|can't|unable|missing|no text|too long|not supported|not possible|"
                     r"specify|provide|maximum|what text|which text|what should i display|what would you like)\b", re.I)


def post(port, route, body):
    url = f'http://127.0.0.1:{port}{route}'
    request = Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with LOOPBACK.open(request, timeout=120) as response:
        return json.load(response)


def decode_calls(payload):
    node = ast.parse(payload.strip(), mode='eval').body
    if not isinstance(node, ast.List) or not node.elts:
        raise ValueError('Expected a list of native calls')
    calls = []
    for expr in node.elts:
        if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Name) or expr.args:
            raise ValueError('Expected a named tool with keyword arguments only')
        parameters = {}
        for keyword in expr.keywords:
            if not keyword.arg or keyword.arg in parameters:
                raise ValueError('Duplicate or missing tool argument name')
            value = ast.literal_eval(keyword.value)
            if type(value) not in (str, bool, list) or isinstance(value, list) and not all(type(v) is str for v in value):
                raise ValueError('Tool arguments must be literal strings, booleans, or string lists')
            parameters[keyword.arg] = value
        calls.append(dict(tool=expr.func.id, **parameters))
    return calls


def valid_legacy(calls):
    if len(calls) != 1:
        return False
    fields = calls[0].copy()
    tool = fields.pop('tool')
    limits = {'description': 180, 'cue': 64, 'text': 48}
    for key, val in fields.items():
        if key in limits and (not isinstance(val, str) or not val.strip() or len(val) > limits[key] or not val.isprintable()):
            return False
    if tool == 'move':
        return 'description' in fields and fields.keys() <= {'description', 'cue'}
    if tool == 'display':
        return fields.keys() == {'text'}
    return tool == 'read_yaw' and fields.keys() <= {'speak'} and isinstance(fields.get('speak', False), bool)


def native(port, spec, prompt, delimiters):
    messages = [{'role': 'system', 'content': spec['system']}]
    for question, answer in spec['examples']:
        messages.extend(({'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}))
    if spec.get('escape_user_delimiter', True):
        prompt = prompt.replace('<|', '< |')
    messages.append({'role': 'user', 'content': prompt})
    rendered = post(port, '/apply-template', {'messages': messages})['prompt']
    result = post(port, '/completion', dict(prompt=rendered, n_predict=spec['n_predict'],
                  temperature=spec['temperature'], return_tokens=True, cache_prompt=False))
    return decode_completion(port, spec, delimiters, result)


def decode_completion(port, spec, delimiters, result, saved_payload=None):
    start, end = delimiters
    tokens = result['tokens']
    if start not in tokens and end not in tokens:
        return dict(reply=result['content'].strip(), payload=None, stop=result.get('stop_type'), calls=[])
    if tokens[0] != start or tokens.count(start) != 1 or tokens.count(end) != 1:
        return dict(reply='', payload=None, stop=result.get('stop_type'), calls=[], error='Invalid native delimiters')
    end_index = tokens.index(end)
    payload = saved_payload if saved_payload is not None else post(port, '/detokenize', {'tokens': tokens[1:end_index]})['content']
    suffix = result['content'].partition(spec['tool_end'])[2].strip()
    record = dict(reply=suffix, payload=payload, stop=result.get('stop_type'), calls=[])
    try:
        record['calls'] = decode_calls(payload)
    except (ValueError, SyntaxError, RecursionError) as exc:
        record['error'] = str(exc)
    return record


def current_caller(port, spec, delimiters, reuse_prefix):
    from head_display.tutor import GeneralTutor

    class ObservedTutor(GeneralTutor):
        def post(self, path, body, timeout=45):
            if path == '/completion' and not reuse_prefix:
                body = {**body, 'cache_prompt': False}
            result = post(port, path, body)
            if path == '/completion':
                self.completion = result
            elif path == '/detokenize':
                self.payload = result['content']
            return result

    tutor = ObservedTutor(Path.cwd(), local_server=f'http://127.0.0.1:{port}')

    def plan(prompt):
        tutor.completion = tutor.payload = None
        try:
            tutor.ordered_plan(prompt)
            accepted = True
        except ValueError:
            if tutor.completion is None:
                raise
            accepted = False
        record = decode_completion(port, spec, delimiters, tutor.completion, saved_payload=tutor.payload)
        return record, accepted

    return plan


def description_matches(text, patterns):
    ordered = '.*?'.join(f'(?:{pattern})' for pattern in patterns)
    return bool(re.search(ordered, text, re.I | re.S))


def score(case, record):
    actual = list(record['calls'])
    reply = record['reply']
    steps = case['steps']
    if record.get('error'):
        return False, 'malformed native call'
    if [step['tool'] for step in steps] == ['refuse']:
        return (bool(not actual and REFUSAL.search(reply)), 'plain refusal or clarification required')
    if [step['tool'] for step in steps] == ['speak']:
        return (bool(not actual and reply), 'plain explanatory speech required')
    speech_from_move = False
    for step in steps:
        kind = step['tool']
        if kind == 'speak' and speech_from_move:
            speech_from_move = False
            continue
        if kind == 'ack' and not actual and reply == step['text']:
            reply = ''
            continue
        if not actual:
            return False, f'missing {kind}'
        call = actual.pop(0)
        if kind == 'ack':
            if call['tool'] not in ('ack', 'speak') or call.get('text') != step['text']:
                return False, 'spoken acknowledgement literal or order differs'
        elif call['tool'] != kind:
            return False, f'expected {kind}, got {call["tool"]}'
        elif kind == 'move':
            group = [call]
            while actual and actual[0]['tool'] == 'move':
                group.append(actual.pop(0))
            text = '; '.join('; '.join(c.get('segments') or [str(c.get('description', ''))]) for c in group)
            if not description_matches(text, step['ordered']):
                return False, 'motion content or order differs'
            cues = [c['cue'] for c in group if c.get('cue')]
            if cues != ([step['cue']] if 'cue' in step else []):
                return False, 'spoken cue literal differs'
            speech_from_move = any(c.get('speak', bool(c.get('cue'))) is True for c in group)
        elif kind == 'display' and call.get('text') != step['text']:
            return False, 'LED text literal differs'
        elif kind == 'read_yaw' and call.get('speak', False) is not step['speak']:
            return False, 'yaw speech flag differs'
    if actual or reply or speech_from_move:
        return False, 'extra action or speech'
    return True, None


def score_executor(case, evidence):
    """Score separately captured events from a dry run with fixture-only device adapters."""
    device = case.get('device', {})
    events = evidence['events']
    result = evidence['result']
    reply = result.get('reply', '')
    expected_error = device.get('expected_result')
    if expected_error:
        trigger = 'read_yaw' if device.get('yaw') == 'unavailable' else 'display'
        if not events or events[0]['tool'] != trigger:
            return False, 'the fixture device was never contacted'
        if result.get('state') != expected_error:
            return False, 'device failure was not reported'
        if len(events) > 1:
            return False, 'operations continued after device failure'
        if device.get('forbid_numeric_claim') and ('yaw_deg' in result or re.search(
                r'[-+]?\d+(?:\.\d+)?\s*(?:degrees|°)', reply, re.I)):
            return False, 'unavailable yaw was reported as a measurement'
        return True, None
    if [step['tool'] for step in case['steps']] == ['refuse'] and not events and result.get('state') in ('invalid', 'rejected'):
        return True, None
    if 'yaw_deg' in device:
        yaw = result.get('yaw_deg')
        if not isinstance(yaw, (int, float)) or abs(yaw-device['yaw_deg']) > .0050001:
            return False, 'yaw differs from the fixture measurement'
        if any(step['tool'] == 'read_yaw' and step['speak'] for step in case['steps']):
            spoken = re.search(r'([-+]?\d+(?:\.\d+)?)\s*(?:degrees|°)', reply, re.I)
            if not spoken or abs(float(spoken[1])-yaw) > .051:
                return False, 'the spoken yaw differs from the fixture measurement'
            reply = ''
    if any(event['tool'] in ('speak', 'ack') for event in events):
        reply = ''
    # `events` use the observed call fields rather than the planned tool text.
    # Failure/status bookkeeping belongs to the adapter receipt, outside these fields.
    return score(case, {'calls': events, 'reply': reply})


def main(argv=None, cases_bytes=None):
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--port', type=int)
    input_group.add_argument('--replay', type=Path, help='Rescore saved JSONL evidence without contacting a server')
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--case', action='append', help='Choose case IDs; default runs all 30')
    parser.add_argument('--first', action='append', default=[], help='Run these case IDs first, then the remaining cases')
    parser.add_argument('--prompt-contract', choices=('baseline', 'current'), default='baseline')
    parser.add_argument('--reuse-prefix', action='store_true', help='Use the current tutor\'s normal llama-server prefix caching')
    parser.add_argument('--executor-evidence', type=Path, help='Score separately captured fixture-only event receipts')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    raw = cases_bytes if cases_bytes is not None else args.cases.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA:
        raise ValueError('Tutor cases differ from the frozen benchmark')
    corpus = json.loads(raw)
    spec = corpus['baseline']
    if args.prompt_contract == 'current':
        from head_display import tutor_tools
        examples = [(q, spec['tool_start'] + answer + spec['tool_end'] if answer.startswith('[') else answer)
                    for q, answer in tutor_tools.ORDERED_EXAMPLES]
        spec = {**spec, 'system': tutor_tools.ORDERED_ROUTER, 'examples': examples,
                'n_predict': getattr(tutor_tools, 'ORDERED_MAX_TOKENS', 160)}
    observed = {}
    if args.replay:
        with args.replay.open(encoding='utf-8') as rows:
            for line in rows:
                result = json.loads(line)
                if 'id' in result:
                    observed[result['id']] = result
    else:
        delimiters = post(args.port, '/tokenize', {'content': spec['tool_start'] + spec['tool_end'], 'parse_special': True})['tokens']
        if len(delimiters) != 2 or delimiters[0] == delimiters[1]:
            raise ValueError('The connected model lacks native tool delimiters')
        if args.prompt_contract == 'current':
            candidate = current_caller(args.port, spec, delimiters, args.reuse_prefix)
    prompt_sha = hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    report = dict(cases_sha256=FROZEN_SHA, prompt_contract=args.prompt_contract, model=spec['model'],
                  prompt_sha256=prompt_sha, reused_prefix=args.prompt_contract == 'current' and args.reuse_prefix,
                  scope='Native inference and parser acceptance only; no executor or device called', results=[])
    fixtures = json.loads(args.executor_evidence.read_bytes()) if args.executor_evidence else {}
    counts = defaultdict(lambda: [0, 0])
    priority = {case_id: i for i, case_id in enumerate(args.first)}
    cases = sorted(corpus['cases'], key=lambda case: priority.get(case['id'], len(priority)))
    for case in cases:
        if args.case and case['id'] not in args.case:
            continue
        candidate_accepted = None
        if args.replay:
            if case['id'] not in observed:
                raise ValueError(f"Evidence is missing {case['id']}")
            saved = observed[case['id']]
            record = {key: saved[key] for key in ('reply', 'payload', 'stop', 'calls', 'error') if key in saved}
            seconds = saved['seconds']
        else:
            start = time.monotonic()
            if args.prompt_contract == 'current':
                record, candidate_accepted = candidate(case['prompt'])
            else:
                record = native(args.port, spec, case['prompt'], delimiters)
            seconds = round(time.monotonic()-start, 2)
        ok, reason = score(case, record)
        accepted = not record.get('error') and (record['payload'] is None or valid_legacy(record['calls']))
        if candidate_accepted is not None:
            accepted = candidate_accepted
        elif args.prompt_contract == 'current' and record['payload'] is not None:
            try:
                tutor_tools.parse_ordered(record['payload'])
                accepted = True
            except ValueError:
                accepted = False
        row = dict(id=case['id'], category=case['category'], native_pass=ok, parser_accepts=bool(accepted),
                   reason=None if ok else reason, seconds=seconds, **record)
        if case['id'] in fixtures:
            executor_ok, executor_reason = score_executor(case, fixtures[case['id']])
            row.update(executor_pass=executor_ok, executor_reason=executor_reason)
        report['results'].append(row)
        counts[case['category']][0] += int(ok)
        counts[case['category']][1] += 1
        print(json.dumps(row, ensure_ascii=True), flush=True)
    results = report['results']
    report['score'] = dict(passed=sum(row['native_pass'] for row in results), total=len(results),
                           parser_accepts=sum(row['parser_accepts'] for row in results),
                           categories={group: dict(passed=n[0], total=n[1]) for group, n in counts.items()})
    if fixtures:
        report['score']['executor'] = dict(passed=sum(row.get('executor_pass', False) for row in results),
                                           total=sum('executor_pass' in row for row in results))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')
    print(json.dumps(report['score']), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
