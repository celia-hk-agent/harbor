"""Route only the selected Agent; sidecar settings are resolved beforehand."""
from urllib.parse import urlsplit

DEEPSEEK_MODELS = ('deepseek-flash', 'deepseek-v4-pro')


def resolve_provider(settings, agent, model):
    result = dict(settings)
    if model.removeprefix('openai/') not in DEEPSEEK_MODELS:
        return result
    key = settings.get('DEEPSEEK_API_KEY', '').strip()
    if not key or key.startswith('replace-with-'):
        raise ValueError('Configure DEEPSEEK_API_KEY for the official DeepSeek models')
    base = settings.get('DEEPSEEK_BASE_URL') or 'https://api.deepseek.com'
    parsed = urlsplit(base)
    if parsed.scheme != 'https' or parsed.hostname != 'api.deepseek.com' or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('DEEPSEEK_BASE_URL must use the official HTTPS api.deepseek.com endpoint')
    result.update(OPENAI_API_KEY=key, OPENAI_BASE_URL=base.rstrip('/'))
    if agent == 'claude-code':
        result.update(ANTHROPIC_API_KEY=key, ANTHROPIC_BASE_URL='https://api.deepseek.com/anthropic')
    return result
