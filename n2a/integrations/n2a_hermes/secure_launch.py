"""Load and unlink one-use inference settings without passing secrets in argv."""
import json
import os
from pathlib import Path
import sys


def main():
    path = Path(sys.argv[1])
    try:
        settings = json.loads(path.read_text())
    finally:
        path.unlink(missing_ok=True)
    allowed = {'MODEL_NAME', 'OPENAI_BASE_URL', 'OPENAI_API_KEY', 'N2A_API_MODE'}
    if set(settings) != allowed or not all(isinstance(v, str) and v for v in settings.values()):
        raise ValueError('Invalid inference settings')
    os.environ.update(settings)
    os.execv(sys.executable, [sys.executable, '-m', 'integrations.n2a_hermes.runner'])


if __name__ == '__main__':
    main()
