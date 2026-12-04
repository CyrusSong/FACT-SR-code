"""Choose a credential for the selected chat-completions endpoint."""
import os
from urllib.parse import urlsplit

from openai import OpenAI


def make_teacher_client(api_key=None, base_url=None):
    if not base_url or base_url.lower() == "none":
        base_url = "https://api.openai.com/v1"
    host = urlsplit(base_url).hostname
    provider_variable = {
        "api.deepseek.com": "DEEPSEEK_API_KEY",
        "api.openai.com": "OPENAI_API_KEY",
    }.get(host)
    key = api_key or os.environ.get("FACTSR_TEACHER_API_KEY")
    if not key and provider_variable:
        key = os.environ.get(provider_variable)
    if not key:
        variable = provider_variable or "FACTSR_TEACHER_API_KEY"
        raise ValueError(f"Set {variable} for the selected teacher endpoint, or use --dry_run.")
    return OpenAI(api_key=key, base_url=base_url)
