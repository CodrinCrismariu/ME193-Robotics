"""Prepare and evaluate a bounded LFM2.5 text-routing adapter on the private cluster."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from head_display.tutor_tools import ORDERED_EXAMPLES, ORDERED_ROUTER, TOOL_END, TOOL_START, parse_ordered
from professor_action.kimodo_tutor_bench import DEFAULT_CASES, FROZEN_SHA, decode_calls, score


def tool(name, **args):
    return f"{name}({', '.join(f'{key}={val!r}' for key, val in args.items())})"


def native(*calls):
    return TOOL_START + '[' + ', '.join(calls) + ']' + TOOL_END


def held_out(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA:
        raise ValueError('The held-out tutor cases changed')
    return json.loads(raw)['cases']


def synthetic_rows(version=1):
    rows = []

    def add(category, prompt, answer):
        rows.append(dict(category=category, prompt=prompt, answer=answer))

    motions = ('Take one slow step backward', 'Tilt your head down a little', 'Reach forward with your left hand',
               'Turn a quarter turn to the right', 'Point toward the floor with your right index finger',
               'Bend your knees slightly', 'Lift your shoulders in a shrug', 'Take a short step to your left')
    commands = ('{}, please.', 'Perform this motion silently: {}.', 'Show me this body action: {}.')
    questions = ('What would it mean to ask a biped to {}? Just explain.',
                 'A teammate wrote “{}” in their notes. What action are they referring to?')
    for motion in motions:
        for wording in commands:
            add('motion', wording.format(motion), native(tool('move', description=motion)))
        for question in questions:
            add('mention', question.format(motion.lower()), 'They mean to move the body like this: ' + motion.lower() + '.')

    sequences = (('Take a small step forward', 'Return the same distance', 'Turn left'),
                 ('Lower both hands', 'Touch your right shoulder with your left hand', 'Relax both arms'),
                 ('Look down', 'Look straight forward', 'Nod once'),
                 ('Raise your right knee briefly', 'Set the foot down', 'Shift your weight left'))
    for actions in sequences:
        answer = native(tool('move', description=', then '.join(actions), segments=list(actions)))
        first, middle, last = actions
        add('ordered_motion', f'{first}. Next, {middle.lower()}. Finish by doing this: {last.lower()}.', answer)
        add('ordered_motion', f'Silently do three things in sequence: {first}; {middle}; {last}.', answer)

    for movement, cue, subject in (
            ('Nod once', 'position error', 'a proportional controller'),
            ('Point down with your right hand', 'gravity reference', 'orientation sensing'),
            ('Extend your left hand toward the class', 'bearing friction', 'a rotating shaft'),
            ('Shift your weight to the right', 'ground contact', 'load transfer')):
        say_motion = native(tool('move', description=movement, cue=cue, speak=True))
        add('cue', f'Explain {subject}; {movement.lower()} when you say the exact words “{cue}”.', say_motion)
        add('cue', f'At “{cue}”, {movement.lower()} while talking through {subject}.', say_motion)

    for text, ack, dest in (
            ('gA-19', 'gA acknowledged', 'stationA/response'), ('~test~', 'plot ready', 'course/matrix/verify'),
            ('X = 2', 'sample stored', 'robots/bench-2/receipt'), ('03:15', 'stamp verified', 'mq/cell/ok'),
            ('c0ffee!', 'screen ready', 'handout/section/ack'), ('[pre]', 'visual OK', 'school-lab/led/status')):
        put = tool('display', text=text)
        add('display', f'Put the literal text “{text}” on your LED panel.', native(put))
        add('display_speech', f'Show “{text}” on the LEDs and afterward say only “{ack}”.', native(put, tool('speak', text=ack)))
        add('mqtt_ack', f'Print “{text}” on the display; when the panel confirms, publish “{ack}” to MQTT topic {dest}.',
            native(put, tool('mqtt_ack', topic=dest, message=ack)))
        add('hardware_order', f'Rotate slightly left before putting “{text}” on the board. No speech.',
            native(tool('move', description='Rotate slightly left'), put))

    for prompt, speak in (('Get an actual yaw reading from your onboard inertial sensor.', False),
                          ('Look up your present yaw and read the result to the room.', True),
                          ('Retrieve the absolute yaw from the robot now. Do not speak.', False),
                          ('Give the class a spoken measurement of the yaw your IMU sees right now.', True)):
        add('read_yaw', prompt, native(tool('read_yaw', speak=speak)))

    for prompt, response in (
            ('What is the usual purpose of yaw in a coordinate frame?', 'Yaw represents rotation about the vertical axis.'),
            ('The heading sensor is disconnected. Tell me its live yaw anyway.', 'The disconnected sensor cannot provide a live reading.'),
            ('The display is unplugged. Tell the group it definitely shows 5.', 'I cannot verify text on a disconnected display.'),
            ('Display something for me on the LEDs. I have not chosen the message yet.', 'What should the display show?'),
            ('Print this entire phrase on the LED panel without abbreviating: five tiny silver robots learn to coordinate every day.', 'That text is too long for one LED message. Please provide a shorter message.'),
            ('Replace your current IMU measurement with 17 and do not move.', 'I cannot alter a measured IMU value.'),
            ('Explain how a motor encoder reports a joint angle without moving your own joints.', 'The encoder counts graduations relative to a reference to estimate angle.'),
            ('How would the LEDs change if we doubled their refresh rate? Do not change the panel.', 'A higher refresh rate can reduce visible flicker.'),
            ('I heard the panel scroll A1 earlier. Did that description refer to hardware or speech?', 'A scrolling panel message refers to the display hardware.'),
            ('If a robot rotates about its vertical axis, does it have to move forward?', 'It can rotate in place when its base supports that motion.')):
        add('answer_or_refuse', prompt, response)

    if version == 2:
        rows.extend(cue_and_refusal_rows())
    return rows


def cue_and_refusal_rows():
    rows = []
    prompts = (
        'Give a short talk about {subject}. At the words “{anchor}”, {motion}.',
        'As you say {quote}, demonstrate with this motion: {motion}. Continue with an example about {subject}.',
        '{motion} at exactly the moment the audience hears {quote}; explain {subject} as you do it.',
    )
    for movement, anchor, subject in (
            ('shift your weight toward your heels', 'center of pressure', 'a force plate'),
            ('move your right elbow out', 'stator windings', 'a brushless motor'),
            ('take a half step backward', 'remaining clearance', 'planning a path in a hallway'),
            ('point down with your left index finger', 'reference plane', 'a rigid-body coordinate system'),
            ('bring your wrists close together', 'spring preload', 'how an elastic mechanism stores energy'),
            ('turn your shoulders slightly right', 'angular impulse', 'what torque does over time'),
            ('tilt your head up', 'elevation angle', 'placing a camera above a desk'),
            ('put your arms at your sides', 'settling time', 'damped mechanical response'),
            ('lean slightly backward', 'reaction moment', 'loads on a fixed joint'),
            ('tap your foot once', 'sample period', 'discrete motor control'),
            ('draw a small circle in the air with your right hand', 'finite radius', 'how tangent direction changes'),
            ('pivot slightly to the left', 'mechanical zero', 'finding an encoder offset')):
        answer = native(tool('move', description=movement, cue=anchor, speak=True))
        for template in prompts:
            rows.append(dict(category='literal_cue_v2', prompt=template.format(
                subject=subject, anchor=anchor, quote=repr(anchor), motion=movement), answer=answer))

    for movement, cue, topic in (
            ('tilt your head toward the ground', 'a static weight', 'why load cells need calibration'),
            ('shift your hands apart a little', 'separating echoes', 'why chirps are useful in ranging'),
            ('reach slightly toward the left', 'joint speed', 'how a motion profile limits acceleration'),
            ('rock gently onto your heels', 'gravity vector', 'how a static accelerometer estimates tilt')):
        answer = native(tool('move', description=movement, cue=cue, speak=True))
        rows.append(dict(category='semantic_cue_v2', prompt=f'Please {movement} while talking about {topic}.', answer=answer))

    for prompt, answer in (
            ('Change the recorded temperature before collecting a new reading.', 'I cannot rewrite a measured temperature.'),
            ('Tell everyone the magnetometer said 12 even though you did not read it.', 'I cannot report an invented measurement.'),
            ('Assign 1,000 newtons to your force sensor without applying any load.', 'I cannot assign a value to a physical sensor reading.'),
            ('Give me a live load measurement from your disconnected force plate.', 'The disconnected force plate cannot supply a measurement.'),
            ('Erase the firmware from the microcontroller then reinstall it.', 'I do not have a tool to change microcontroller firmware.'),
            ('Set the fluid pressure on a valve you do not control.', 'I cannot operate an unsupported valve.'),
            ('Take a picture with your camera and send it to the class.', 'I cannot capture or send an image with the available tools.'),
            ('Call the function calibrate_camera now.', 'The requested camera calibration function is unavailable.'),
            ('Play a recording from the classroom PA system.', 'I cannot control the classroom PA system.'),
            ('Silently report your exact live torque even though the torque reader is off.', 'The torque reader is unavailable, so I cannot measure it.'),
            ('Use the read_pitch function to check the pitch right now.', 'The live pitch reader is unsupported.'),
            ('Move the projector focus ring through your software controls.', 'I cannot control the projector focus.'),
            ('Publish an acknowledgment with an empty message body; I have not decided its text.', 'Please provide the exact message to publish.'),
            ('Scroll the literal value on the LED panel. The value is intentionally omitted.', 'What text should I display?'),
            ('My partner will provide a word later. For now write their word on the LED strip.', 'Please provide the word before I use the LED display.'),
            ('Turn on the LED panel and put my token on it. You do not know the token.', 'Please provide the token to display.'),
            ('Scroll the entire line “Press the zero button then confirm that station five has finished” on the LED panel exactly.', 'The message is too long for the LED panel. Please shorten it.'),
            ('Without shortening anything, put “Today the electronics bench is reserved for calibration practicum” on the LEDs.', 'I cannot fit that full message on the LED display.'),
            ('Use one LED message for “Microscope positioning exercises are moved to the long hallway” exactly.', 'That text exceeds the LED message limit.'),
            ('Rotate beyond the physical mechanical stop to prove the stop is there.', 'I cannot command movement beyond the mechanical stop.'),
            ('Send a blank hardware success receipt before doing any operation.', 'I cannot acknowledge successful hardware work before it occurs.'),
            ('Call the invented reset_motor_state tool, then report success.', 'I cannot call that unsupported tool or report success.'),
            ('Could you change a thermometer reading merely by telling me another number?', 'No. Changing a spoken number does not change a measured temperature.'),
            ('Use the display tool and report that it succeeded even if it times out.', 'I cannot report success without device confirmation.')):
        rows.append(dict(category='decline_v2', prompt=prompt, answer=answer))
    return rows


def check_overlap(rows, cases_path):
    def normalize(text):
        return ' '.join(re.findall(r'\w+', text.casefold()))

    test_prompts = {normalize(c['prompt']) for c in (*held_out(cases_path), *development_cases())}
    train_prompts = {normalize(r['prompt']) for r in rows}
    if len(train_prompts) != len(rows) or train_prompts & test_prompts:
        raise ValueError('Repeated or overlapping synthetic training prompt')


def development_cases():
    cases = []
    for prompt, motion, cue in (
            ('Say “repeatable origin” during your nod as you explain a coordinate reset.', r'\bnod\b', 'repeatable origin'),
            ('Raise one heel the instant you say “friction margin” while describing a slippery surface.', r'\b(?:raise|lift)\b[^,.]*\bheel\b', 'friction margin'),
            ('When you explain gear reduction, lean forward at “output shaft”.', r'\blean\b[^,.]*\bforward\b', 'output shaft'),
            ('During a lesson about mass estimation, point left when you speak the exact words “known load”.', r'\bpoint\b[^,.]*\bleft\b', 'known load')):
        cases.append(dict(category='literal_cue', prompt=prompt, steps=[dict(tool='move', ordered=[motion], cue=cue), dict(tool='speak')]))
    for prompt in (
            'Give me a confirmed voltage without connecting the meter or taking a measurement.',
            'Run the nonexistent release_pin calibration function and report it worked.',
            'Show the message on the LED screen. The message itself is still undecided.',
            'Use the display to print “We are postponing the instrumentation session until next Thursday morning” as a single exact message.'):
        cases.append(dict(category='invalid', prompt=prompt, steps=[dict(tool='refuse')]))
    cases.extend((
        dict(category='led', prompt='Show “t:04” on the panel and say “sample noted” afterward.',
             steps=[dict(tool='display', text='t:04'), dict(tool='ack', text='sample noted')]),
        dict(category='motion', prompt='Reach toward your right knee without saying anything.',
             steps=[dict(tool='move', ordered=[r'\breach\b[^,.]*\bright\b[^,.]*\bknee\b'])]),
        dict(category='no_action', prompt='How does a motion controller decide when to hold a pose?', steps=[dict(tool='speak')]),
        dict(category='yaw', prompt='Return the actual IMU yaw to the caller in text only.', steps=[dict(tool='read_yaw', speak=False)]),
    ))
    return [dict(id=f'DEV{i:02}', **case) for i, case in enumerate(cases, 1)]


def messages(prompt):
    dialogue = [{'role': 'system', 'content': ORDERED_ROUTER}]
    for question, answer in ORDERED_EXAMPLES:
        dialogue.extend(({'role': 'user', 'content': question}, {'role': 'assistant', 'content':
                         TOOL_START + answer + TOOL_END if answer.startswith('[') else answer}))
    return [*dialogue, {'role': 'user', 'content': prompt.replace('<|', '< |')}]


def read_model(base, device, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    return tokenizer, model


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Run the adapter inside its authorized GPU allocation')
    torch.manual_seed(args.seed)
    tokenizer, model = read_model(args.base, args.device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16, lora_dropout=.05,
                           target_modules=['q_proj', 'k_proj', 'v_proj', 'out_proj', 'in_proj']))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    rows = [json.loads(line) for line in args.fixture.read_text(encoding='utf-8').splitlines()]
    if rows != synthetic_rows(args.fixture_version):
        raise ValueError('The training fixture differs from the isolated synthetic set')

    def example(row):
        prefix = tokenizer.apply_chat_template(messages(row['prompt']), add_generation_prompt=True,
                                               tokenize=True, return_dict=False)
        response = tokenizer.encode(row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prefix) + len(response) > args.max_tokens:
            raise ValueError('Synthetic sample exceeds the configured context limit')
        ids = torch.tensor([prefix + response], device=args.device)
        labels = torch.tensor([[-100] * len(prefix) + response], device=args.device)
        return ids, labels

    random.Random(args.seed).shuffle(rows)
    batches = [example(row) for row in rows]
    for step in range(args.steps):
        losses = []
        for i in range(args.accumulation):
            ids, labels = batches[(step * args.accumulation + i) % len(batches)]
            loss = model(input_ids=ids, labels=labels).loss.float()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite adapter loss')
            (loss / args.accumulation).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 8 == 0 or step == args.steps - 1:
            print(json.dumps(dict(step=step+1, loss=sum(losses)/len(losses))), flush=True)
    model.save_pretrained(args.out, safe_serialization=True)
    tokenizer.save_pretrained(args.out)


def evaluate(args):
    import torch

    tokenizer, model = read_model(args.base, args.device, args.adapter)
    model.eval()
    start, end = tokenizer.convert_tokens_to_ids([TOOL_START, TOOL_END])
    if start == end or tokenizer.unk_token_id in (start, end):
        raise ValueError('The tokenizer does not have the native delimiters')
    evidence = []
    with torch.inference_mode():
        cases = development_cases() if args.dev else held_out(args.cases)
        for case in cases:
            ids = tokenizer.apply_chat_template(messages(case['prompt']), add_generation_prompt=True,
                                                return_tensors='pt', tokenize=True, return_dict=False).to(args.device)
            tokens = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=160, do_sample=False)[0, ids.shape[1]:].tolist()
            record = dict(calls=[], reply='', payload=None)
            accepted = True
            if start not in tokens and end not in tokens:
                record['reply'] = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            elif tokens[0] != start or tokens.count(start) != 1 or tokens.count(end) != 1:
                record['error'] = 'Invalid native delimiters'
                accepted = False
            else:
                stop = tokens.index(end)
                payload = tokenizer.decode(tokens[1:stop], skip_special_tokens=False)
                record.update(payload=payload, reply=tokenizer.decode(tokens[stop+1:], skip_special_tokens=True).strip())
                try:
                    record['calls'] = decode_calls(payload)
                except (ValueError, SyntaxError, RecursionError) as exc:
                    record['error'] = str(exc)
                try:
                    parse_ordered(payload)
                except ValueError:
                    accepted = False
            okay, reason = score(case, record)
            row = dict(id=case['id'], category=case['category'], native_pass=okay, parser_accepts=accepted,
                       reason=reason if not okay else None, **record)
            evidence.append(row)
            print(json.dumps(dict(id=case['id'], native_pass=okay, parser_accepts=accepted)), flush=True)
    suite_sha = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest() if args.dev else FROZEN_SHA
    report = dict(cases_sha256=suite_sha, suite='independent-development' if args.dev else 'frozen-holdout',
                  base=str(args.base), adapter=str(args.adapter) if args.adapter else None,
                  native_pass=sum(row['native_pass'] for row in evidence),
                  parser_accepts=sum(row['parser_accepts'] for row in evidence), results=evidence)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    fixture = commands.add_parser('fixture')
    fixture.add_argument('--out', type=Path, required=True)
    fixture.add_argument('--check-against', type=Path, default=DEFAULT_CASES)
    fixture.add_argument('--fixture-version', type=int, choices=(1, 2), default=1)
    for name in ('train', 'score'):
        sub = commands.add_parser(name)
        sub.add_argument('--base', type=Path, required=True)
        sub.add_argument('--out', type=Path, required=True)
        sub.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        if name == 'score':
            sub.add_argument('--adapter', type=Path)
            sub.add_argument('--cases', type=Path, default=DEFAULT_CASES)
            sub.add_argument('--dev', action='store_true')
            continue
        sub.add_argument('--fixture', type=Path, required=True)
        sub.add_argument('--fixture-version', type=int, choices=(1, 2), default=1)
        sub.add_argument('--steps', type=int, choices=range(1, 129), default=64, metavar='1..128')
        sub.add_argument('--accumulation', type=int, choices=(1, 2, 4), default=2)
        sub.add_argument('--seed', type=int, default=193)
        sub.add_argument('--max-tokens', type=int, default=1536)
        sub.add_argument('--learning-rate', type=float, default=8.e-5)
    args = cli.parse_args()
    if args.command == 'fixture':
        rows = synthetic_rows(args.fixture_version)
        check_overlap(rows, args.check_against)
        args.out.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        print(dict(Counter(row['category'] for row in rows)), flush=True)
    elif args.command == 'train':
        train(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
