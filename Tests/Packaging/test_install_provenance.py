"""Source identity, whole-distribution checks and install concurrency."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import install_provenance as provenance
from install_local import install_integrated


def git(root, *args):
    return subprocess.check_output(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                                    *args], cwd=root, text=True).strip()


def source_repo(path):
    git(path, 'init', '-q', '-b', 'main')
    version = path / provenance.VERSION_FILE
    version.parent.mkdir(parents=True)
    version.write_text('__version__ = "1.0.0"\nBUILD_NUMBER = 5\n')
    git(path, 'add', '.')
    git(path, 'commit', '-qm', 'Source')
    return provenance.identity(path, provenance.integrated(path))


def distribution(path, source):
    path.mkdir()
    for name in provenance.PAYLOAD:
        (path / name).write_text(name)
    (path / 'build.json').write_text(json.dumps(source))
    receipt = dict(schema=2, source=source, ok=True, destination=str(path),
                   payload_sha256=provenance.payload_hashes(path))
    (path / provenance.RECEIPT).write_text(json.dumps(receipt))
    return receipt


def test_integrated_rechecks_branch_and_linked_worktree(tmp_path):
    expected = source_repo(tmp_path)
    linked = tmp_path.parent / (tmp_path.name + '-linked')
    git(tmp_path, 'worktree', 'add', '-q', '-b', 'topic', str(linked))
    with pytest.raises(ValueError, match='main'):
        provenance.integrated(linked)
    (linked / 'edit').write_text('pending')
    with pytest.raises(ValueError, match='Dirty checkout'):
        provenance.integrated(tmp_path)
    (linked / 'edit').unlink()
    assert provenance.integrated(tmp_path) == expected['source_commit']


def test_build_input_identity_across_private_and_public_commits(tmp_path):
    original = source_repo(tmp_path)
    (tmp_path / 'notes').write_text('internal')
    git(tmp_path, 'add', 'notes')
    git(tmp_path, 'commit', '-qm', 'Notes')
    same = provenance.identity(tmp_path, provenance.integrated(tmp_path))
    assert same == dict(original, source_commit=same['source_commit'])
    (tmp_path / 'Package.swift').write_text('changed')
    git(tmp_path, 'add', 'Package.swift')
    git(tmp_path, 'commit', '-qm', 'Changed build')
    assert provenance.identity(tmp_path, provenance.integrated(tmp_path))['inputs_sha256'] != same['inputs_sha256']


def test_receipt_binds_source_default_destination_validation_and_cli(tmp_path):
    source = source_repo(tmp_path)
    install = tmp_path / 'suite'
    receipt = distribution(install, source)
    with pytest.raises(ValueError, match='Install and validate'):
        provenance.verified_install(install, source, validated=True)
    receipt['distribution_validated'] = 'qualified'
    (install / provenance.RECEIPT).write_text(json.dumps(receipt))
    assert provenance.verified_install(install, source, validated=True) == receipt
    with pytest.raises(ValueError):
        provenance.verified_install(install, dict(source, build=6))
    alternate = tmp_path / 'moved'
    install.rename(alternate)
    with pytest.raises(ValueError):
        provenance.verified_install(alternate, source, validated=True)
    alternate.rename(install)
    (install / 'Converter').write_text('tampered')
    with pytest.raises(ValueError, match='payload'):
        provenance.verified_install(install, source, validated=True)


def test_finder_view_state_in_a_plain_folder_keeps_the_install_verified(tmp_path):
    source = source_repo(tmp_path)
    install = tmp_path / 'suite'
    install.mkdir()
    for name in provenance.PAYLOAD - {'licenses'}:
        (install / name).write_text(name)
    (install / 'licenses').mkdir()
    (install / 'licenses/notice.txt').write_text('notice')
    (install / 'build.json').write_text(json.dumps(source))
    receipt = dict(schema=2, source=source, ok=True, destination=str(install),
                   payload_sha256=provenance.payload_hashes(install))
    (install / provenance.RECEIPT).write_text(json.dumps(receipt))
    for folder in (install, install / 'licenses'):
        (folder / '.DS_Store').write_bytes(b'Finder view state')
    assert provenance.verified_install(install, source) == receipt
    (install / 'licenses/added.txt').write_text('unexpected')
    with pytest.raises(ValueError, match='payload'):
        provenance.verified_install(install, source)


def test_lock_refuses_concurrent_install(tmp_path):
    with provenance.locked(tmp_path):
        with pytest.raises(ValueError, match='Another suite'), provenance.locked(tmp_path):
            pytest.fail('second installer acquired the same lock')


def test_identical_verified_reinstall_preserves_rollback(tmp_path, monkeypatch):
    import install_local
    repo = tmp_path / 'repo'
    repo.mkdir()
    source = source_repo(repo)
    monkeypatch.setattr(install_local, 'ROOT', repo)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    apps = tmp_path / 'Applications'
    apps.mkdir()
    distribution(apps / 'KmzSuite', source)
    rollback = apps / '.KmzSuite-rollback.zip'
    rollback.write_bytes(b'previous working installation')
    install_integrated(apps / 'KmzSuite')
    assert rollback.read_bytes() == b'previous working installation'
