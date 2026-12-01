"""Content-addressed local images containing fixed code/assets, never trial inputs."""
import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

from scripts.dev.docker_image import ensure_local_image, MissingLocalImage


def pinned_base(image_id):
    # BuildKit treats bare `FROM sha256:...` as a registry repository. Give the
    # verified local ID a content-addressed tag instead; never resolve `latest`.
    tag = 'n2a-base:' + image_id.removeprefix('sha256:')
    def validate(details):
        if details['Id'] != image_id:
            raise ValueError('Pinned base image identity changed')
    try:
        ensure_local_image(tag, validate)
    except MissingLocalImage:
        subprocess.run(['docker', 'image', 'tag', image_id, tag], check=True, timeout=30)
        ensure_local_image(tag, validate)
    return tag


def tree_files(source, destination):
    return {str(Path(destination) / path.relative_to(source)): path
            for path in sorted(source.rglob('*')) if path.is_file()
            and not any(part in {'__pycache__', '.DS_Store', '.git'} for part in path.relative_to(source).parts)}


def fingerprint(files, dockerfile):
    digest = hashlib.sha256(dockerfile.encode())
    for name, path in sorted(files.items()):
        digest.update(name.encode() + b'\0')
        content = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                content.update(block)
        digest.update(content.digest())
    return digest.hexdigest()


def cached_image(kind, files, dockerfile, cache):
    """Only stage a build context on a cache miss; serialize concurrent exporters."""
    key = fingerprint(files, dockerfile)
    tag = f'n2a-{kind}:{key}'
    cache.mkdir(parents=True, exist_ok=True)

    def validate(details):
        if (details.get('Config', {}).get('Labels') or {}).get('n2a.cache.sha256') != key:
            raise ValueError(f'Cached image {tag} has unexpected content labels; remove it and retry')

    with (cache / f'{kind}-{key}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            details = ensure_local_image(tag, validate)
            reused = True
        except MissingLocalImage:
            with tempfile.TemporaryDirectory(prefix=f'{kind}-', dir=cache) as directory:
                context = Path(directory)
                for name, source in files.items():
                    target = context / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                if fingerprint({name: context / name for name in files}, dockerfile) != key:
                    raise ValueError('Source changed while preparing cached image; retry export')
                (context / 'Dockerfile').write_text(dockerfile)
                log = cache / f'{kind}-{key}.log'
                with log.open('w') as output:
                    result = subprocess.run(['docker', 'build', '--label', f'n2a.cache.sha256={key}',
                                             '-t', tag, str(context)], stdout=output, stderr=subprocess.STDOUT, timeout=1200)
                if result.returncode:
                    raise ValueError(f'Cached {kind} image build failed; inspect {log}')
            details = ensure_local_image(tag, validate)
            reused = False
    return {'image': tag, 'id': details['Id'], 'fingerprint': key, 'reused': reused}
