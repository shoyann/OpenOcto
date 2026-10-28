"""OpenAI visual manipulation policy; no simulator truth enters this package."""
def __getattr__(name):
    if name == "VisualPolicy":
        from .gpt import VisualPolicy
        return VisualPolicy
    raise AttributeError(name)

__all__ = ["VisualPolicy"]
