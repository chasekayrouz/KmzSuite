"""Exercise a distribution and bind successful checks to a managed install."""
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from install_provenance import RECEIPT, locked, verified_install

ROOT = Path(__file__).resolve().parents[1]


def validate(directory):
    path = directory / RECEIPT
    with locked(directory.parent) if path.exists() else nullcontext():
        receipt = json.loads(path.read_text()) if path.is_file() and not path.is_symlink() else {}
        managed = receipt.get('schema') == 2
        if managed:
            verified_install(directory, receipt['source'])
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        report = ROOT / '.local/validation' / f'viewer-receipt-{stamp}.json'
        for command in (
            ['scripts/check_versions.py', '--distribution', directory],
            ['scripts/render_todo.py', '--check'],
            ['scripts/smoke-viewers.py', directory, '--in-place', '--report', report],
            ['scripts/smoke-native.py', '--distribution', directory],
        ):
            subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
        if managed:
            receipt = verified_install(directory, receipt['source'])
            receipt['distribution_validated'] = stamp
            with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as handle:
                json.dump(receipt, handle, indent=2)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, path)


if __name__ == '__main__':
    validate(Path(sys.argv[1]).absolute())
