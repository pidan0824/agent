"""Shared release I/O: stage multi-file artifacts and publish only complete directories."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

from agent_simulation.data.common import require

ROOT = Path(__file__).resolve().parents[2]


def read_rows(path):
    path = Path(path)
    result = []
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    result.append(json.loads(line))
                except ValueError as error:
                    raise ValueError(f'{path}:{line_number}: {error}') from error
    return result


def write_rows(path, values):
    with Path(path).open('x', encoding='utf-8') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def output_path(path, *, root=ROOT):
    path = Path(path).resolve()
    require(path.is_relative_to(root), 'Output must stay inside this project')
    return path


def new_directory(path, *, root=ROOT):
    path = output_path(path, root=root)
    path.mkdir(parents=True, exist_ok=False)
    return path


@contextmanager
def published_directory(path, *, root=ROOT):
    """Failed stages remain inspectable; rerunning never needs to delete the final path."""
    target = output_path(path, root=root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_name('.' + target.name + '.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not target.exists(), f'Release already exists: {target}')
        stage = Path(tempfile.mkdtemp(prefix='.' + target.name + '.pending-', dir=target.parent))
        try:
            yield stage
            require((stage / 'manifest.json').is_file(), 'Release manifest was not completed')
            require(not target.exists(), f'Release already exists: {target}')
            stage.rename(target)
        except BaseException as error:
            error.add_note(f'Release not published: {target}; staging files retained at {stage}. Rerun the same command to rebuild from the saved inputs.')
            raise
