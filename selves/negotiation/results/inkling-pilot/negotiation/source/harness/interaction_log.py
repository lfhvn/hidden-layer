"""Durable request journal for staged agent experiments; no game-specific logic."""

import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


class Paused(Exception):
    pass


class InteractionLog:
    def __init__(self, directory, config, sources, call, max_calls=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = (self.directory / '.lock').open('w')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = {'config': config, 'source_sha256': {
                name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in sources.items()}}
            path = self.directory / 'config.json'
            if path.exists():
                old = json.loads(path.read_text())
                if any(old[key] != value for key, value in manifest.items()):
                    raise ValueError('Configuration or sources changed; use a new output directory')
            else:
                write_json(path, {**manifest, 'created_utc': datetime.now(timezone.utc).isoformat()})
                for name, source in sources.items():
                    target = self.directory / 'source' / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(Path(source).read_bytes())
            self.path = self.directory / 'events.jsonl'
            self.events = [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []
        except BaseException:
            self.lock.close()
            raise
        self.call, self.max_calls = call, max_calls
        self.index, self.new_calls = 0, 0

    def ask(self, prompt, seed, **identity):
        request = {'index': self.index, 'prompt': prompt, 'seed': seed, **identity}
        if self.index < len(self.events):
            event = self.events[self.index]
            if any(event.get(key) != value for key, value in request.items()):
                raise ValueError(f'Replay mismatch at call {self.index}')
        else:
            if self.max_calls is not None and self.new_calls >= self.max_calls:
                raise Paused()
            try:
                response = self.call(prompt, seed)
            except Exception as error:
                response = {'error': f'{type(error).__name__}: {error}'}
            event = {**request, 'utc': datetime.now(timezone.utc).isoformat(), 'response': response}
            with self.path.open('a') as file:
                file.write(json.dumps(event, sort_keys=True) + '\n')
                file.flush()
                os.fsync(file.fileno())
            self.events.append(event)
            self.new_calls += 1
        self.index += 1
        response = event['response']
        if response.get('error'):
            raise ValueError(response['error'])
        if response.get('finish') == 'length':
            raise ValueError(f'Output truncated at call {self.index - 1}')
        return response['text']

    def usage(self):
        result = {'calls': len(self.events)}
        for field in ('tokens_in', 'tokens_out', 'latency_s'):
            values = [event['response'].get(field) for event in self.events]
            result[field] = sum(values) if all(value is not None for value in values) else None
        return result

    def close(self):
        self.lock.close()
