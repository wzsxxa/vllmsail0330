"""Extract only the operation and target categories needed to review the five office cases.

This diagnostic runs on closed sessions. It never runs in the action planner, never imports
a model and never copies screenshots, arbitrary text, formulas, paths or reference results.
"""
import sys
import hashlib
import json
from pathlib import Path

CASES = ('15aece23', '57667013', 'edb61b14', '0a211154', 'b21acd93')
ROLES = ('title', 'text', 'image', 'all', 'body', 'shape')
OBJECT_EDIT = ('move', 'font', 'color', 'replace', 'rotate', 'size', 'align', 'fill',
               'center', 'stretch', 'fit', 'bold', 'italic', 'scale', 'remove')


def selection(op, cmd, app):
    # Only known structural fields go into the archive. Other values are never serialized.
    if app == 'libreoffice_impress' and len(cmd) > 1:
        page = str(cmd[1]) if type(cmd[1]) == int else cmd[1] if cmd[1] == 'all' else ''
        if op in ('show', 'background'):
            return page, ''
        if op in OBJECT_EDIT and len(cmd) > 2:
            what = cmd[2]
            if type(what) == int:
                return page, '#' + str(what)
            return page, what if what in ROLES else 'other'
    if app == 'libreoffice_writer':
        if op == 'select' and cmd[1:2] == ['paragraph'] and len(cmd) == 4:
            if type(cmd[2]) == type(cmd[3]) == int:
                return '', f'paragraph {cmd[2]}..{cmd[3]}'
        if op == 'select' and cmd[1:2] == ['all']:
            return '', 'all'
        if op == 'spacing' and len(cmd) == 2 and type(cmd[1]) in (int, float):
            return '', 'spacing ' + str(cmd[1])
    return '', ''


def explain(s):
    if s.startswith('role resolved:'):
        return 'role'
    if s.startswith('protected prior setting:'):
        return 'conflict'
    if 'use show before' in s:
        return 'view'
    return ''


def main(name):
    assert name in ('scopeA', 'scopeB')
    dossier = []
    for arm in ('raw', 'ui', 'limit', 'joint'):
        tag = name + '_' + arm
        visits = Path('raw/visits', tag + '.jsonl')
        table = {x['id'][:8]: x for x in map(json.loads, visits.read_bytes().splitlines())}
        assert len(table) == 91
        for code in CASES:
            q = table[code]
            payload = Path('app/desk/out', tag, q['id'], 'done.json').read_bytes()
            assert hashlib.sha256(payload).hexdigest() == q['receipt']
            doc = json.loads(payload)
            events = []
            for trial, step in zip(doc['trace'], q['steps'], strict=True):
                for a, b in zip(trial['actions'], step['ops'], strict=True):
                    kind = b['tool']
                    page, target = selection(kind, a['cmd'], q['domain'])
                    events.append(dict(turn=trial['i'] + 1, tool=kind, err=b['err'],
                                       page=page, target=target, reason=explain(a['result'])))
            assert len(events) == q['nops']
            dossier.append(dict(run=tag, task=q['id'], score=q['score'], receipt=q['receipt'],
                                steps=events))
    out = Path('raw/desktop', name + '.edits.jsonl')
    body = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in dossier)
    if out.exists():
        assert out.read_text() == body
    else:
        out.write_text(body)
    print(name, len(dossier), 'executions', sum(len(d['steps']) for d in dossier), 'actions')


if __name__ == '__main__':
    for group in sys.argv[1:]:
        main(group)
