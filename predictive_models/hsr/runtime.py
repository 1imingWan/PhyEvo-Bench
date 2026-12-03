"""Pinned source verification and model-compatible CUDA library loading."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def verified_source_revision(relative):
    """Verify packaged source bytes without depending on a checkout's .git folder."""
    components = json.loads((ROOT / 'configs/third_party.json').read_text())
    component = next(entry for entry in components if entry['directory'] == relative)
    revision = component['revision']
    if not revision:
        raise RuntimeError('No pinned source revision for ' + relative)
    manifest = json.loads((ROOT / 'configs/source_hashes.json').read_text())
    files = [entry for entry in manifest if entry['distribution'] == 'included'
             and entry['path'].startswith(relative.rstrip('/') + '/')]
    if not files:
        raise RuntimeError('No source hashes recorded for ' + relative)
    for entry in files:
        observed = hashlib.sha256((ROOT / entry['path']).read_bytes()).hexdigest()
        if observed != entry['release_sha256']:
            raise RuntimeError('Packaged source checksum mismatch: ' + entry['path'])
    return revision


def prepare_backend(model):
    """Load DDLP's cuDNN backend in the active Python environment."""
    if model != 'ddlp':
        return
    import fcntl
    import os
    import shutil
    import subprocess
    import sys
    import tempfile

    target = ROOT / '.runtime/cudnn-9.5.1.17'
    lib = target / 'nvidia/cudnn/lib'
    library = lib / 'libcudnn.so.9'
    if os.environ.get('PHYEVO_CUDNN_BACKEND') == str(lib):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / 'cudnn.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.is_file():
            staging = Path(tempfile.mkdtemp(prefix='cudnn-', dir=target.parent))
            try:
                print('Installing DDLP cuDNN backend (first run only)...', flush=True)
                subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                                '--target', str(staging),
                                'nvidia-cudnn-cu12==9.5.1.17'], check=True)
                if not (staging / 'nvidia/cudnn/lib/libcudnn.so.9').is_file():
                    raise RuntimeError('cuDNN backend installation is incomplete.')
                staging.rename(target)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = str(lib) + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env['LD_PRELOAD'] = str(library) + (' ' + env['LD_PRELOAD'] if env.get('LD_PRELOAD') else '')
    env['PHYEVO_CUDNN_BACKEND'] = str(lib)
    os.execve(sys.executable, [sys.executable, '-B', str(Path(sys.argv[0]).resolve()), *sys.argv[1:]], env)
