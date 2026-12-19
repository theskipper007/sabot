"""One module per provider. Each backend exposes call(req) -> Response, model_info(model)
and version(); the client in ..client adds caching, spend control and usage accounting."""


def make_backend(name: str, host: str = "http://localhost:11434"):
    if name == "anthropic":
        from .anthropic import AnthropicBackend
        return AnthropicBackend()
    if name == "ollama":
        from .ollama import OllamaBackend
        return OllamaBackend(host)
    if name == "fake":
        from .fake import FakeBackend
        return FakeBackend()
    raise ValueError(f"unknown backend {name!r}")
