"""Bind an installed distribution to committed build inputs and its verified payload."""
import ast
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from macos_apps import APPS, bundle_hashes

VERSION_FILE = 'Sources/KmzCore/kmzcore/version.py'
BUILD_INPUTS = (
    'Apps', 'Sources', 'Tools', 'resources', 'packaging', 'Package.swift', 'Package.resolved',
    'pyproject.toml', 'setup.py', '.python-version', 'requirements-build.lock', 'LICENSE', 'README.md',
    'scripts/build.sh', 'scripts/build.py', 'scripts/install_provenance.py', 'scripts/environment.sh', 'scripts/check_versions.py',
    *(f'docs/{Path(app).stem}.html' for app in APPS),
)
PAYLOAD = set(APPS) | {'Converter', 'kmzconvert', 'licenses', 'LICENSE.txt',
                       'THIRD_PARTY_NOTICES.txt', 'build.json'}
RECEIPT = '.kmz-install.json'


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root)


def worktrees(root):
    return [Path(os.fsdecode(field[9:])) for field in
            git(root, 'worktree', 'list', '--porcelain', '-z').split(b'\0') if field.startswith(b'worktree ')]


def integrated(root):
    if git(root, 'branch', '--show-current').strip() != b'main':
        raise ValueError('Install from clean local main.')
    for path in worktrees(root):
        if git(path, 'status', '--porcelain', '--untracked-files=normal'):
            raise ValueError(f'Commit or set aside changes before installing. Dirty checkout: {path}')
    return git(root, 'rev-parse', 'HEAD').decode().strip()


def release_numbers(root, commit):
    source = git(root, 'show', f'{commit}:{VERSION_FILE}')
    numbers = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('__version__', 'BUILD_NUMBER'):
                numbers[node.targets[0].id] = ast.literal_eval(node.value)
    version = numbers['__version__']
    build = numbers.get('BUILD_NUMBER')  # Older releases used a dotted CFBundleVersion.
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version):
        raise ValueError('Invalid release version')
    if build is not None and (type(build) is not int or not 0 < build < 2**63):
        raise ValueError('Build number must be a positive signed 64-bit integer')
    return version, build


def identity(root, commit):
    version, build = release_numbers(root, commit)
    if build is None:
        raise ValueError('The selected source predates install provenance.')
    entries = git(root, 'ls-tree', '-r', '-z', commit, '--', *BUILD_INPUTS)
    return dict(source_commit=commit, version=version, build=build, inputs_sha256=sha256(entries).hexdigest())


def payload_hashes(directory):
    entries = {p.name for p in directory.iterdir()} - {RECEIPT, '.DS_Store'}
    if entries != PAYLOAD or any((directory / name).is_symlink() for name in PAYLOAD):
        raise ValueError('Installed suite layout differs from the verified distribution')
    return bundle_hashes(directory, sorted(PAYLOAD), installed=True)


def verified_install(directory, expected, *, validated=False):
    receipt_path = directory / RECEIPT
    if directory != directory.resolve() or receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError(f'No verified source install at {directory}')
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('schema') != 2 or not receipt.get('ok') or receipt.get('source') != expected
            or receipt.get('destination') != str(directory)
            or (validated and not receipt.get('distribution_validated'))):
        raise ValueError(f'Install and validate this source at {directory} first.')
    manifest = json.loads((directory / 'build.json').read_text())
    if any(manifest.get(k) != v for k, v in expected.items()) or payload_hashes(directory) != receipt.get('payload_sha256'):
        raise ValueError('Installed payload or build manifest differs from its receipt.')
    return receipt


@contextmanager
def locked(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f'Another suite operation is using {directory}') from error
        yield
    finally:
        os.close(fd)
