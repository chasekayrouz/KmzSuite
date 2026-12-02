"""Validate a staged distribution, then atomically install durable user apps."""
import argparse
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile
from macos_apps import APPS, atomic_publish, require_stopped, validate_bundle
from install_provenance import PAYLOAD, RECEIPT, git, identity, integrated, locked, payload_hashes, verified_install, worktrees
from installed_apps import archive_rollback, installed_directory, isolated_smoke, register

ROOT = Path(__file__).resolve().parents[1]


def check_distribution(directory, checkout=ROOT):
    subprocess.run([checkout / '.venv/bin/python', checkout / 'scripts/check_versions.py',
                    '--distribution', directory], cwd=checkout, check=True)


def install(source, current, output, *, expected=None, build_root=None):
    verify = partial(check_distribution, checkout=build_root) if build_root else check_distribution
    source, current = Path(source).resolve(strict=True), Path(current).absolute()
    if current != current.resolve():
        raise RuntimeError('Installation paths must be real directories')
    if current.resolve().is_relative_to(ROOT):
        raise RuntimeError('Production apps must be outside the checkout')
    if not any(current.resolve().is_relative_to(base) for base in (Path.home() / 'Applications', Path('/Applications'))):
        raise RuntimeError('Choose a durable location under an Applications directory')
    require_stopped(current)
    if current.exists() and not (current / '.kmz-install.json').is_file():
        raise RuntimeError('Refusing to replace an unmanaged application directory')
    allowed = PAYLOAD | {RECEIPT, '.DS_Store'}
    if current.exists() and any(p.name not in allowed for p in current.iterdir()):
        raise RuntimeError('Installed directory contains additional user files; preserve them before updating')
    rollback = current.parent / f'.{current.name}-rollback.zip'
    if rollback.is_symlink() or (rollback.exists() and not rollback.is_file()):
        raise RuntimeError('Rollback must be a regular archive')
    if rollback.exists():
        with ZipFile(rollback) as zipped:
            owners = [n for n in zipped.namelist() if n.endswith('/.kmz-install.json')]
            if len(owners) != 1 or not json.loads(zipped.read(owners[0])).get('ok'):
                raise RuntimeError('Refusing to replace an unmanaged rollback archive')
    for name in APPS:
        validate_bundle(source / name)
    verify(source)
    current.parent.mkdir(parents=True, exist_ok=True)
    stage = current.parent / ('.KmzSuite-install-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    promoted = False
    had_current = current.exists()
    rollback_stage = current.parent / (stage.name + '-rollback.zip')
    try:
        subprocess.run(['/usr/bin/ditto', '--rsrc', '--extattr', '--acl', str(source), str(stage)], check=True)
        verify(stage)
        isolation_output = ROOT.parent / ('.KmzSuite-install-verification-' + stage.name.rsplit('-', 1)[-1])
        receipt = isolated_smoke(stage, build_root or ROOT, isolation_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(isolation_output), str(output))
        if expected is not None:
            manifest = json.loads((stage / 'build.json').read_text())
            if any(manifest.get(k) != v for k, v in expected.items()):
                raise ValueError('Staged build differs from the selected source')
            receipt.update(schema=2, source=expected, destination=str(current),
                           installed_utc=datetime.now(timezone.utc).isoformat(), payload_sha256=payload_hashes(stage))
        (stage / '.kmz-install.json').write_text(json.dumps(receipt, indent=2) + '\n')
        require_stopped(current)
        if had_current:
            archive_rollback(current, rollback_stage, output / 'rollback-roundtrip')
        if expected is not None and integrated(ROOT) != expected['source_commit']:
            raise ValueError('Integrated source changed while building or verifying the candidate')
        require_stopped(current)
        atomic_publish(stage, current)
        promoted = True
        if expected is not None:
            verified_install(current, expected)
        register(current)
        if had_current:
            os.replace(rollback_stage, rollback)
    except BaseException:
        if promoted and had_current:
            require_stopped(current)
            atomic_publish(stage, current)
            register(current)
        elif promoted:
            require_stopped(current)
            current.rename(stage)
        if stage.exists():
            require_stopped(stage)
            shutil.rmtree(stage)
        if had_current and not promoted:
            register(current)  # Candidate smoke may have registered a stage path.
        rollback_stage.unlink(missing_ok=True)
        raise
    if had_current:
        if stage.exists():
            try:
                shutil.rmtree(stage)  # Only the superseded, managed rollback.
            except OSError:
                print('Old rollback cleanup failed; usable installation is intact. Inspect:', stage)
        print('One previous working distribution retained:', rollback)
    print('Installed:', current)
    print('Launch KmzSuite, KmzViewer, Kmz2Viewer, KmzConvert or KmzCoMet with Cmd+Space.')


def already_installed(destination, expected, reconcile):
    if not destination.exists():
        return False
    receipt_file = destination / RECEIPT
    if receipt_file.is_symlink() or not receipt_file.is_file():
        raise ValueError('Refusing to replace an unmanaged destination')
    receipt = json.loads(receipt_file.read_text())
    if not receipt.get('ok'):
        raise ValueError('Previous install has no successful verification receipt')
    allowed = PAYLOAD | {RECEIPT, '.DS_Store'}
    if any(p.name not in allowed for p in destination.iterdir()):
        raise ValueError('Installed directory contains additional user files')
    old = json.loads((destination / 'build.json').read_text())
    if (tuple(map(int, old['version'].split('.'))) > tuple(map(int, expected['version'].split('.')))
            or old.get('build', 0) > expected['build']):
        raise ValueError('Refusing to downgrade the installed suite')
    if receipt.get('schema') == 2:
        prior = receipt['source']
        verified_install(destination, prior)
        if prior == expected:
            print('Already installed and verified:', destination)
            return True
        if subprocess.run(['git', 'merge-base', '--is-ancestor', prior['source_commit'], expected['source_commit']],
                          cwd=ROOT, stderr=subprocess.DEVNULL).returncode and not reconcile:
            raise ValueError('Installed source history differs. Review it and use --reconcile-installed REASON.')
    return False


def install_integrated(destination, reconcile=None):
    destination = destination.absolute()
    if destination != destination.resolve() or not any(
        base in destination.parents for base in (Path.home() / 'Applications', Path('/Applications'))
    ):
        raise ValueError('Choose a real destination under an Applications directory')
    common = Path(os.fsdecode(git(ROOT, 'rev-parse', '--path-format=absolute', '--git-common-dir').strip()))
    with locked(common):
        commit = integrated(ROOT)
        if any(destination.is_relative_to(path) for path in worktrees(ROOT)) or any(
                path.suffix == '.app' for path in destination.parents):
            raise ValueError('Install outside checkouts and application bundles')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with locked(destination.parent):
            if any(destination.parent.glob('.KmzSuite-install-*')):
                raise ValueError(f'Review retained installation staging in {destination.parent} before retrying.')
            expected = identity(ROOT, commit)
            if already_installed(destination, expected, reconcile):
                return
            require_stopped(destination)
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            output = ROOT / '.local/validation/install' / stamp
            # Build exactly the committed tree. Ignored files, previous products and personal data stay out.
            (ROOT / '.local').mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='install-source-', dir=ROOT / '.local') as scratch:
                checkout = Path(scratch) / 'source'
                subprocess.run(['git', 'clone', '--quiet', '--local', '--no-checkout', str(ROOT), str(checkout)], check=True)
                subprocess.run(['git', '-C', str(checkout), 'checkout', '--quiet', '--detach', commit], check=True)
                (checkout / '.cache').mkdir()
                cache = ROOT / '.cache/uv'
                cache.mkdir(parents=True, exist_ok=True)
                (checkout / '.cache/uv').symlink_to(cache, target_is_directory=True)
                env = {k: v for k, v in os.environ.items() if not k.startswith(
                    ('PYTHON', 'QT_', 'DYLD_', 'VIRTUAL_ENV', 'CONDA', '_PYI', 'KMZ_BUILD_'))}
                subprocess.run(['./scripts/build.sh'], cwd=checkout, env=env, check=True)
                install(checkout / 'build/latest', destination, output, expected=expected, build_root=checkout)
            if reconcile:
                (output / 'reconciliation.txt').write_text(reconcile + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=installed_directory())
    parser.add_argument('--reconcile-installed', metavar='REASON', help='Reviewed reason for replacing divergent history')
    args = parser.parse_args()
    try:
        install_integrated(args.destination, (args.reconcile_installed or '').strip())
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Installation stopped: {error}\n')


if __name__ == '__main__':
    main()
