"""Fsync-backed intent/results and immutable sequential-stage evidence."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
from .contracts import FatalRunError, canonical, digest


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        stream.write(canonical(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if load(path) != value:
            raise FatalRunError(f'Immutable artifact changed: {path.name}')
    else:
        atomic(path, value)


def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a')
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


class RequestLedger:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def paths(self, request_id):
        stem = digest(request_id)
        return self.folder/f'{stem}.intent.json', self.folder/f'{stem}.result.json'

    def known(self, request_id, payload_hash):
        intent, result = self.paths(request_id)
        if not intent.exists():
            if result.exists():
                raise FatalRunError('Result without request intent')
            return None
        record = load(intent)
        if record['payload_hash'] != payload_hash:
            raise FatalRunError('Request identity reused with different payload')
        if not result.exists():
            raise FatalRunError('Request outcome unknown after interruption; request will not be resent')
        return load(result)

    def begin(self, request_id, payload_hash, metadata):
        intent, _ = self.paths(request_id)
        if intent.exists():
            raise FatalRunError('Duplicate request intent')
        immutable(intent, dict(request_id=request_id, payload_hash=payload_hash, **metadata))

    def finish(self, request_id, value):
        intent, result = self.paths(request_id)
        if not intent.exists():
            raise FatalRunError('Missing request intent')
        immutable(result, value)

    def results(self):
        return [load(p) for p in sorted(self.folder.glob('*.result.json'))]

    def unresolved(self):
        return [p for p in self.folder.glob('*.intent.json')
                if not p.with_name(p.name.replace('.intent.', '.result.')).exists()]


class StageGate:
    def __init__(self, folder, order):
        self.path = Path(folder)/'STEPS.json'
        self.order = order
        self.current = None
        self.data = load(self.path) if self.path.exists() else {
            'order': order, 'steps': {s: {'status': 'pending'} for s in order}}
        if self.data['order'] != order:
            raise FatalRunError('Stage order changed')

    def verify(self, name):
        record = self.data['steps'][name]
        if record['status'] != 'passed':
            raise FatalRunError(f'Preceding stage incomplete: {name}')
        for path, sha in record['artifacts'].items():
            if not Path(path).is_file() or file_hash(path) != sha:
                raise FatalRunError(f'Stage evidence changed: {name}')

    def enter(self, name):
        for prior in self.order[:self.order.index(name)]:
            self.verify(prior)
        self.current = name
        if self.data['steps'][name]['status'] == 'passed':
            self.verify(name)
            return False
        self.data['steps'][name] = {'status': 'running'}
        atomic(self.path, self.data)
        return True

    def passed(self, paths):
        if not self.current or not paths:
            raise FatalRunError('Missing stage evidence')
        self.data['steps'][self.current] = {'status': 'passed',
            'artifacts': {str(Path(p).resolve()): file_hash(p) for p in paths}}
        atomic(self.path, self.data)

    def blocked(self, reason):
        if self.current:
            self.data['steps'][self.current] = {'status': 'blocked', 'reason': reason}
            atomic(self.path, self.data)
