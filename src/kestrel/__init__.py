"""Kestrel: Out-of-Tree vLLM V1 Tool-RTT KV Offload Policy & Transparent OpenAI Agent Proxy."""

from kestrel.proxy.server import KestrelProxyConfig, KestrelVLLMProxy, create_proxy_app
from kestrel.vllm_plugin.cache_policy import KestrelToolAwarePolicy

__version__ = "0.3.0"
__all__ = [
    "KestrelProxyConfig",
    "KestrelToolAwarePolicy",
    "KestrelVLLMProxy",
    "__version__",
    "create_proxy_app",
]
