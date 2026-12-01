"""Freeze an N2A task into a Harbor trial: Agent main + private environment sidecar."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from n2a_service.package import load_package
from scripts.dev.docker_image import ensure_local_image, MissingLocalImage
from scripts.dev.n2a_image_cache import cached_image, tree_files, pinned_base
from scripts.dev.build_phone_api_assets import build as build_phone_assets

AGENT_SERVICE_FILES = ['__init__.py', 'client.py', 'mock.py', 'worker.py', 'calendar.py', 'phone_catalog.py', 'phone_settings.json', 'api_catalog.py']
PHONE_ASSET_LOCK = threading.Lock()

HERMES_RUNTIME_DOCKERFILE = '''FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git gcc g++ libffi-dev && rm -rf /var/lib/apt/lists/*
COPY hermes-source /opt/hermes
ENV HERMES_RUNTIME_DIR=/opt/hermes/tools
COPY hermes-artifacts /opt/hermes/tools
WORKDIR /opt/hermes
# Hermes PM owns its fresh dependency environment; never mutate a user's installed profile.
RUN HERMES_VERBOSE=1 python -m pm.build_env --source /opt/hermes --out /opt/hermes/.venv --python /usr/local/bin/python --no-install-project --sealed
ENV PATH="/opt/hermes/.venv/bin:$PATH" PYTHONPATH="/opt/hermes:/app" HERMES_HOME="/app/hermes-home"
WORKDIR /app
'''
HERMES_APP_DOCKERFILE = '''COPY n2a_service /app/n2a_service
COPY n2a_protocol /app/n2a_protocol
COPY n2a_orchestrator /app/n2a_orchestrator
COPY integrations /app/integrations
RUN printf '#!/bin/sh\\nexec /opt/hermes/.venv/bin/python -m hermes_cli.main "$@"\\n' > /usr/local/bin/hermes && chmod 755 /usr/local/bin/hermes
CMD ["sleep", "infinity"]
'''
ACP_BASE_DOCKERFILE = """COPY --from=n2a_node /usr/local/bin/node /usr/local/bin/node
COPY --from=n2a_node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
RUN pip install --no-cache-dir agent-client-protocol==0.12.1 && apt-get update && apt-get install -y --no-install-recommends curl git ca-certificates ripgrep && rm -rf /var/lib/apt/lists/*
"""
ACP_SOURCE_DOCKERFILE = """WORKDIR /app
ENV PYTHONPATH=/app
COPY n2a_service /app/n2a_service
COPY n2a_protocol /app/n2a_protocol
COPY n2a_orchestrator /app/n2a_orchestrator
COPY integrations /app/integrations
CMD ["sleep", "infinity"]
"""
ACP_APP_DOCKERFILE = ACP_BASE_DOCKERFILE + 'RUN npm install -g @openai/codex@0.163.0 @anthropic-ai/claude-code@2.1.306 @agentclientprotocol/codex-acp@1.12.0 @zed-industries/claude-code-acp@0.16.2\n' + ACP_SOURCE_DOCKERFILE
OPENCLAW_APP_DOCKERFILE = ACP_BASE_DOCKERFILE + 'RUN npm install -g openclaw@2026.10.5\n' + ACP_SOURCE_DOCKERFILE
OPENCLAW_NODE_IMAGE = 'public.ecr.aws/docker/library/node:24-bookworm-slim'
ACP_NODE_IMAGE = 'public.ecr.aws/docker/library/node:22-bookworm-slim'
HERMES_DOCKERFILE = HERMES_RUNTIME_DOCKERFILE + HERMES_APP_DOCKERFILE


def freeze_hermes(hermes_source, environment, artifact_cache=None):
    """Only tracked, frozen source and hash-checked PM archives enter an image."""
    revision = subprocess.check_output(['git', '-C', str(hermes_source), 'rev-parse', 'HEAD'], text=True).strip()
    archive = subprocess.check_output(['git', '-C', str(hermes_source), 'archive', revision])
    source = environment / 'hermes-source'
    source.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(source, filter='data')
    lock_bytes = (source / 'pm/lock.json').read_bytes()
    artifacts = environment / 'hermes-artifacts'
    artifacts.mkdir()
    (artifacts / '.keep').touch()
    if artifact_cache:
        lock = json.loads(lock_bytes)['packages']
        accepted = {a['sha256'] for name in ['python', 'uv'] for a in lock[name]['artifacts'].values() if isinstance(a, dict)}
        for cached in sorted(artifact_cache.glob('*.tar.gz')):
            digest = hashlib.sha256(cached.read_bytes()).hexdigest()
            if digest not in accepted:
                raise ValueError(f'Artifact is not a pinned Hermes Python/uv archive: {cached.name}')
            destination = artifacts / f'fetch-{digest}' / cached.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(cached, destination)
    return revision, hashlib.sha256(lock_bytes).hexdigest()


def validate_runtime_image(image, revision, lock_hash):
    def validate(details):
        labels = details.get('Config', {}).get('Labels') or {}
        if labels.get('n2a.hermes.revision') != revision or labels.get('n2a.hermes.lock-sha256') != lock_hash:
            raise ValueError('Hermes runtime image does not match the frozen source and PM lock; rebuild it')
    return ensure_local_image(image, validate)['Id']


def hermes_identity(source):
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    lock = subprocess.check_output(['git', '-C', str(source), 'show', f'{revision}:pm/lock.json'])
    return revision, hashlib.sha256(lock).hexdigest()


def fixed_images(frontend, python_image_prefix, runtime_image_id, engine='hermes'):
    cache = ROOT / 'runs/image-cache'
    python_image = f'{python_image_prefix}:3.12-slim'
    try:
        base = ensure_local_image(python_image, lambda details: None)
    except MissingLocalImage:
        subprocess.run(['docker', 'pull', python_image], check=True, timeout=300)
        base = ensure_local_image(python_image, lambda details: None)
    service_dockerfile = (ROOT / 'n2a_service/Dockerfile').read_text().replace('FROM python:3.12-slim', f"FROM {pinned_base(base['Id'])}", 1)
    service_dockerfile += '\nCOPY collect.py /app/collect.py\n'
    files = tree_files(ROOT / 'n2a_service', 'n2a_service')
    files.update(tree_files(ROOT / 'n2a_protocol', 'n2a_protocol'))
    files.update(tree_files(ROOT / 'n2a_orchestrator', 'n2a_orchestrator'))
    files.update(tree_files(ROOT / 'task_packages/schemas', 'task_packages/schemas'))
    if frontend:
        files.update(tree_files(frontend, 'static'))
        files.update(tree_files(ROOT / 'public/infra', 'static/infra'))
        service_dockerfile += 'COPY static /app/static\n'
    # The only generated image input is fixed collector code, never the task or tokens.
    with tempfile.TemporaryDirectory(prefix='n2a-collector-') as directory:
        collector = Path(directory) / 'collect.py'
        collector.write_text(COLLECT)
        files['collect.py'] = collector
        service = cached_image('service', files, service_dockerfile, cache)
    files = {f'n2a_service/{name}': ROOT / 'n2a_service' / name for name in AGENT_SERVICE_FILES}
    files.update(tree_files(ROOT / 'n2a_protocol', 'n2a_protocol'))
    files.update(tree_files(ROOT / 'n2a_orchestrator', 'n2a_orchestrator'))
    files.update(tree_files(ROOT / 'integrations/n2a_hermes', 'integrations/n2a_hermes'))
    files.update(tree_files(ROOT / 'integrations/n2a_acp', 'integrations/n2a_acp'))
    dockerfile = (f'FROM {pinned_base(runtime_image_id)}\n' + HERMES_APP_DOCKERFILE if engine == 'hermes'
                  else f"FROM {pinned_base(base['Id'])}\n" + (OPENCLAW_APP_DOCKERFILE if engine == 'openclaw' else ACP_APP_DOCKERFILE))
    if engine != 'hermes':
        node_image = OPENCLAW_NODE_IMAGE if engine == 'openclaw' else ACP_NODE_IMAGE
        try:
            node = ensure_local_image(node_image, lambda details: None)
        except MissingLocalImage:
            subprocess.run(['docker', 'pull', node_image], check=True, timeout=300)
            node = ensure_local_image(node_image, lambda details: None)
        dockerfile = f"FROM {pinned_base(node['Id'])} AS n2a_node\n" + dockerfile
    main = cached_image('main', files, dockerfile, cache)
    return {'main': main, 'n2a': service}
COLLECT = '''import shutil
from pathlib import Path
from n2a_service.runtime import Runtime, now
r = Runtime(Path('/data/runs'), Path('/app/task_packages'))
runs = r.list_runs()
if len(runs) != 1:
    raise RuntimeError('Expected one trial')
run_id = runs[0]['runId']
r.tick(run_id)
if r.store(run_id).read()['phase'] not in {'completed', 'timeout', 'failed'}:
    with r.store(run_id).transaction() as (db, state, config):
        state.update(phase='failed', auto=False, error='Agent container stopped before run completion')
        for turn in state['turns']:
            if turn['status'] in {'queued', 'running'}:
                turn.update(status='failed', outcome='failed', summary=state['error'], finishedAt=now())
                r.capture(db, state, turn['eventId'], 'after_failure')
        r.audit(db, state, 'harbor.agent_stopped', {}, 'verifier')
r.export(run_id)
shutil.copytree(Path('/data/runs') / run_id / 'evidence', '/tmp/n2a-evidence', dirs_exist_ok=True)
shutil.copyfile(Path('/data/runs') / run_id / 'manifest.json', '/tmp/n2a-evidence/input-manifest.json')
'''


def export(task, output, engine='mock', hermes_source=None, frontend=None, ui_port=None, user_policy='approve', python_image_prefix='python', hermes_artifact_cache=None, hermes_runtime_image=None, start_mode='auto', debug=False, cache_images=False, user_input_mode='direct', post_task_ms=0, audio_delivery='clock', real_phone=False, restore_seed=None, rollback_enabled=False, clock_mode="event"):
    if clock_mode not in {'event', 'realtime', 'demo'}:raise ValueError('Invalid phone clock mode')
    if audio_delivery not in {'clock','playback'}:raise ValueError('Invalid audio delivery mode')
    if type(post_task_ms) is not int or not 0 <= post_task_ms <= 86400000:
        raise ValueError('Invalid post-task duration')
    with PHONE_ASSET_LOCK:
        build_phone_assets()
    package = load_package(task / 'task.json')
    if output.exists():
        raise ValueError('Output already exists; choose a new task directory')
    if ui_port is not None and not 1 <= ui_port <= 65535:
        raise ValueError('UI port must be 1–65535')
    if not re.fullmatch(r'[a-zA-Z0-9./_-]+', python_image_prefix):
        raise ValueError('Python image prefix must be a registry/repository without a tag')
    if engine not in {'mock', 'hermes', 'codex', 'claude-code', 'openclaw'}:
        raise ValueError('Unsupported agent engine')
    if engine == 'hermes' and not hermes_source:
        raise ValueError('Hermes requires --hermes-source')
    if cache_images and (engine == 'mock' or (engine == 'hermes' and not hermes_runtime_image)):
        raise ValueError('Cached exports require a supported real agent; Hermes also requires --hermes-runtime-image')
    if user_input_mode not in {'direct', 'visual'}:
        raise ValueError('Unknown user input mode')
    if frontend and not (frontend / 'runtime.html').is_file():
        raise ValueError('Build frontend first: npm run build:n2a')
    environment = output / 'environment'
    service = environment / 'service'
    service.mkdir(parents=True)
    for name, content in package['files'].items():
        dest = service / 'task_packages' / task.name / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    if not cache_images:
        for target in (service, environment):
            for package_name in ('n2a_protocol', 'n2a_orchestrator'):
                shutil.copytree(ROOT / package_name, target / package_name, ignore=shutil.ignore_patterns('__pycache__', 'build', '*.egg-info'))
        shutil.copytree(ROOT / 'n2a_service', service / 'n2a_service', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(ROOT / 'task_packages/schemas', service / 'task_packages/schemas')
        dockerfile = (ROOT / 'n2a_service/Dockerfile').read_text().replace('FROM python:', f'FROM {python_image_prefix}:', 1)
        (service / 'collect.py').write_text(COLLECT)
        dockerfile += '\nCOPY collect.py /app/collect.py\n'
        if frontend:
            shutil.copytree(frontend, service / 'static')
            shutil.copytree(ROOT / 'public/infra', service / 'static/infra', dirs_exist_ok=True)
            dockerfile += 'COPY static /app/static\n'
        (service / 'Dockerfile').write_text(dockerfile)
        client = environment / 'n2a_service'
        client.mkdir()
        for name in AGENT_SERVICE_FILES:
            shutil.copyfile(ROOT / 'n2a_service' / name, client / name)
    revision = None
    runtime_image_id = None
    if engine == 'hermes':
        # Export tracked source at an immutable commit. No .env, profile, .git or host credentials.
        revision, lock_hash = hermes_identity(hermes_source) if hermes_runtime_image else freeze_hermes(hermes_source, environment, hermes_artifact_cache)
        if hermes_runtime_image:
            runtime_image_id = validate_runtime_image(hermes_runtime_image, revision, lock_hash)
            dockerfile = f'FROM {hermes_runtime_image}\n' + HERMES_APP_DOCKERFILE
        else:
            dockerfile = HERMES_DOCKERFILE.replace('FROM python:', f'FROM {python_image_prefix}:', 1)
        if not cache_images:
            dest = environment / 'integrations/n2a_hermes'
            shutil.copytree(ROOT / 'integrations/n2a_hermes', dest, ignore=shutil.ignore_patterns('__pycache__'))
            (environment / 'Dockerfile').write_text(dockerfile)
    elif engine in {'codex', 'claude-code', 'openclaw'}:
        hermes_runtime_image = None
        if not cache_images:
            for integration in ['n2a_hermes', 'n2a_acp']:
                shutil.copytree(ROOT / 'integrations' / integration, environment / 'integrations' / integration, ignore=shutil.ignore_patterns('__pycache__'))
            node_image = OPENCLAW_NODE_IMAGE if engine == 'openclaw' else ACP_NODE_IMAGE
            recipe = OPENCLAW_APP_DOCKERFILE if engine == 'openclaw' else ACP_APP_DOCKERFILE
            (environment / 'Dockerfile').write_text(f'FROM {node_image} AS n2a_node\nFROM {python_image_prefix}:3.12-slim\n' + recipe)
    else:
        (environment / 'Dockerfile').write_text(f'FROM {python_image_prefix}:3.12-slim\nWORKDIR /app\nCOPY n2a_service /app/n2a_service\nCOPY n2a_protocol /app/n2a_protocol\nCOPY n2a_orchestrator /app/n2a_orchestrator\nCMD ["sleep", "infinity"]\n')
    images = fixed_images(frontend, python_image_prefix, runtime_image_id, engine) if cache_images else {}
    if images:
        service_config = f'''    image: {images['n2a']['id']}
    pull_policy: never
    volumes:
      - type: bind
        source: {json.dumps(str((service / 'task_packages' / task.name).resolve()))}
        target: {json.dumps('/app/task_packages/' + task.name)}
        read_only: true
        bind:
          create_host_path: false
'''
    else:
        service_config = '    build:\n      context: ./service\n'
    if restore_seed is not None:
        # Operator evidence is mounted only in the service, never the Agent image or task package.
        # The host directory protects the seed from other users. Only the file is
        # mounted, so the service's fixed non-root UID can read it without gaining
        # access to the host directory or requiring the host UID to match.
        seed_dir = environment / 'private'
        seed_dir.mkdir(mode=0o700)
        seed_file = seed_dir / 'rollback-seed.json'
        seed_file.touch(mode=0o600, exist_ok=False)
        seed_file.write_text(json.dumps(restore_seed, ensure_ascii=False))
        seed_file.chmod(0o444)
        if not images:
            service_config += '    volumes:\n'
        service_config += ('      - type: bind\n        source: ' + json.dumps(str(seed_file.resolve()))
                           + '\n        target: /private/rollback-seed.json\n        read_only: true\n'
                             '        bind:\n          create_host_path: false\n')
    agent_token, operator_token = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    command = ['python', '-m', 'n2a_service', '--host', '0.0.0.0', '--port', '8080', '--runs', '/data/runs',
               '--auto-run', '--wait-for-agent', '--task', task.name, '--user-policy', user_policy, '--start-mode', start_mode, '--user-input-mode', user_input_mode]
    if rollback_enabled:
        command += ['--enable-rollback']
    if restore_seed is not None:
        command += ['--restore-seed', '/private/rollback-seed.json']
    if post_task_ms:
        command += ['--post-task-ms', str(post_task_ms)]
    command += ['--audio-delivery', audio_delivery, '--clock-mode', clock_mode]
    if real_phone: command += ['--real-phone']
    if debug:
        command += ['--debug']
    if frontend:
        command += ['--static', '/app/static']
    mapping = f'    ports: ["127.0.0.1:{ui_port}:8080"]\n' if ui_port else ''
    # Model credentials (owner, judge, NPCs) are interpolated by docker compose at launch, never written here.
    # Dynamic-script tasks also need the owner model chain for EventScheduleAgent and their NPC people.
    scripted = bool(package.get('script'))
    simulated_user = ''.join(f'      {key}: "${{{key}:-}}"\n' for key in
                             ('N2A_SIM_USER_PROTOCOL', 'N2A_SIM_USER_MODEL', 'N2A_SIM_USER_BASE_URL', 'N2A_SIM_USER_API_KEY')) \
        if scripted or any(package.get(key) for key in ('simulatedUser', 'judge', 'npcs')) else ''
    simulated_user += ''.join(f'      {key}: "${{{key}:-}}"\n' for key in
                              ('N2A_JUDGE_PROTOCOL', 'N2A_JUDGE_MODEL', 'N2A_JUDGE_BASE_URL', 'N2A_JUDGE_API_KEY')) if package.get('judge') else ''
    simulated_user += ''.join(f'      {key}: "${{{key}:-}}"\n' for key in
                              ('N2A_NPC_PROTOCOL', 'N2A_NPC_MODEL', 'N2A_NPC_BASE_URL', 'N2A_NPC_API_KEY', 'N2A_NPC_SESSION_HEADER')) if package.get('npcs') or scripted else ''
    simulated_user += ''.join(f'      {key}: "${{{key}:-}}"\n' for key in
                              ('N2A_SCHEDULER_PROTOCOL', 'N2A_SCHEDULER_MODEL', 'N2A_SCHEDULER_BASE_URL', 'N2A_SCHEDULER_API_KEY',
                               'N2A_SCHEDULER_SESSION_HEADER', 'N2A_SCHEDULER_EFFORT', 'N2A_PLANNER_TOKEN')) if scripted else ''
    if not package.get('npcs') and not scripted:
        simulated_user += ''.join(f'      {key}: "${{{key}:-}}"\n' for key in ('N2A_NPC_BASE_URL', 'N2A_NPC_API_KEY', 'N2A_NPC_MODEL'))
    (environment / 'docker-compose.yaml').write_text(f'''services:
  main:
{('    pull_policy: never' + chr(10)) if images else ''}    extra_hosts: ["host.docker.internal:host-gateway"]
    depends_on:
      n2a:
        condition: service_healthy
    environment:
      HTTP_PROXY: ${{N2A_CONTAINER_PROXY:-}}
      HTTPS_PROXY: ${{N2A_CONTAINER_PROXY:-}}
      NO_PROXY: localhost,127.0.0.1,n2a
      N2A_ENGINE: {engine}
      N2A_URL: http://n2a:8080
      N2A_AGENT_TOKEN: {agent_token}
      N2A_HERMES_REVISION: {revision or 'not-used'}
      HERMES_ALLOW_ROOT_GATEWAY: "1"
  n2a:
{service_config}    extra_hosts: ["host.docker.internal:host-gateway"]
    environment:
      HTTP_PROXY: ${{N2A_CONTAINER_PROXY:-}}
      HTTPS_PROXY: ${{N2A_CONTAINER_PROXY:-}}
      NO_PROXY: localhost,127.0.0.1,n2a
      N2A_OPERATOR_TOKEN: {operator_token}
      N2A_AGENT_TOKEN: {agent_token}
      N2A_VISION_MODEL: ${{N2A_VISION_MODEL:-}}
      N2A_SPEECH_BASE_URL: ${{N2A_SPEECH_BASE_URL:-}}
      N2A_SPEECH_API_KEY: ${{N2A_SPEECH_API_KEY:-}}
      N2A_STT_MODEL: ${{N2A_STT_MODEL:-}}
      N2A_TTS_MODEL: ${{N2A_TTS_MODEL:-}}
{simulated_user}    command: {json.dumps(command)}
{mapping}    expose: ["8080"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"]
      interval: 1s
      timeout: 3s
      retries: 20
''')
    access = output / 'operator-access.json'
    access.write_text(json.dumps({'url': f'http://127.0.0.1:{ui_port}/runtime.html' if ui_port and frontend else None,
                                 'operatorToken': operator_token}, indent=2))
    access.chmod(0o600)
    (output / 'export-manifest.json').write_text(json.dumps({'engine': engine, 'hermesRevision': revision,
        'harborAgent': engine, 'interactionDriver': 'n2a' if engine != 'mock' else None,
        'taskHashes': package['hashes'], 'userPolicy': user_policy, 'uiPort': ui_port, 'pythonImagePrefix': python_image_prefix,
        'hermesRuntimeImage': hermes_runtime_image, 'hermesRuntimeImageId': runtime_image_id, 'startMode': start_mode, 'debug': debug,
        'cachedImages': images,
        'embeddedFrontend': bool(frontend),
        'userInputMode': user_input_mode, 'clockMode': clock_mode, 'postTaskMs': post_task_ms, 'simulatedUser': bool(package.get('simulatedUser')), 'judge': bool(package.get('judge')), 'npcs': bool(package.get('npcs')), 'script': scripted,
        'agentTimeoutSec': (package['task']['execution']['timeoutMs'] + post_task_ms) / 1000 + 180}, indent=2))
    (output / 'instruction.md').write_text('Listen for N2A notifications and act according to USER.md and MEMORY.md using native API tools. Judge whether action is needed. Keep listening until the complete run is terminal. The bridge controls notification admission; do not inspect future scenario files.\n')
    (output / 'task.toml').write_text('''version = "1.0"
artifacts = [{ source = "/tmp/n2a-evidence", service = "n2a" }]
[metadata]
category = "notification-agent"
difficulty = "easy"
tags = ["n2a", "api", "sidecar"]
[agent]
timeout_sec = 420.0
[verifier]
timeout_sec = 30.0
environment_mode = "separate"
[[verifier.collect]]
service = "n2a"
command = "python /app/collect.py"
timeout_sec = 300.0
[environment]
build_timeout_sec = 1200.0
cpus = 2
memory_mb = 4096
''')
    task_toml = output / 'task.toml'
    if engine != 'mock':
        task_toml.write_text(task_toml.read_text() + '\n[interaction]\ndriver = "integrations.harbor.n2a_driver:N2ADriver"\n')
    task_toml.write_text(task_toml.read_text().replace('timeout_sec = 420.0', f"timeout_sec = {(package['task']['execution']['timeoutMs'] + post_task_ms) / 1000 + 180}"))
    if images:
        task_toml.write_text(task_toml.read_text().replace('[environment]\n', f'[environment]\ndocker_image = "{images["main"]["id"]}"\n'))
    tests = output / 'tests'
    tests.mkdir()
    (tests / 'test.sh').write_text('''#!/bin/bash
set -eu
python - <<'PYVERIFY'
import json
from pathlib import Path
result = json.loads(Path('/tmp/n2a-evidence/result.json').read_text())
score = int(result['phase'] == 'completed' and result['reward'] == 1 and not result['missingEvaluations'])
Path('/logs/verifier/reward.txt').write_text(str(score))
print(json.dumps(result, ensure_ascii=False))
PYVERIFY
''')
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, default=ROOT / 'task_packages/meeting-task')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engine', choices=['mock', 'hermes', 'codex', 'claude-code', 'openclaw'], default='mock')
    parser.add_argument('--hermes-source', type=Path, default=ROOT.parent / 'hermes-agent')
    parser.add_argument('--frontend', type=Path, default=ROOT / 'dist-n2a')
    parser.add_argument('--no-frontend', action='store_true')
    parser.add_argument('--ui-port', type=int)
    parser.add_argument('--user-policy', choices=['manual', 'inactive', 'approve', 'reject'], default='approve')
    parser.add_argument('--python-image-prefix', default='python', help='Python repository, e.g. public.ecr.aws/docker/library/python when Docker Hub is unavailable')
    parser.add_argument('--hermes-artifact-cache', type=Path, help='Optional directory of complete Python/uv .tar.gz archives, verified against the frozen Hermes lock')
    parser.add_argument('--hermes-runtime-image', help='Reuse a local PM-built image with matching Hermes revision and lock labels')
    parser.add_argument('--start-mode', choices=['auto', 'manual'], default='auto')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--post-task-ms', type=int, default=0, help='Allow free interaction after freezing scenario results')
    parser.add_argument('--cache-images', action='store_true', help='Reuse fixed code/frontend images; mount frozen task inputs read-only (local Docker)')
    parser.add_argument('--user-input-mode', choices=['direct', 'visual'], default='direct', help='Visual waits for the Studio phone to type and send user.message')
    parser.add_argument('--clock-mode', choices=['event', 'realtime', 'demo'], default='event')
    parser.add_argument('--audio-delivery', choices=['clock','playback'], default='clock')
    parser.add_argument('--real-phone', action='store_true')
    args = parser.parse_args()
    export(args.task.resolve(), args.output.resolve(), args.engine, args.hermes_source.resolve(),
           None if args.no_frontend else args.frontend.resolve(), args.ui_port, args.user_policy, args.python_image_prefix, args.hermes_artifact_cache, args.hermes_runtime_image, args.start_mode, args.debug, args.cache_images, args.user_input_mode, args.post_task_ms, args.audio_delivery, args.real_phone, clock_mode=args.clock_mode)
