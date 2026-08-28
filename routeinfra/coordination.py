# SPDX-License-Identifier: Apache-2.0
"""Redis-backed short-lived leases for clustered control-plane coordination."""

from __future__ import annotations

from typing import Any, Optional


_RELEASE_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""

_RENEW_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('pexpire', KEYS[1], ARGV[2])
end
return 0
"""


class RedisLeaseCoordinator:
    def __init__(self, url: str, *, namespace: str = "routeinfra", client: Optional[Any] = None) -> None:
        if client is None:
            try:
                import redis
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError("Redis coordination requires routeinfra[controller]") from exc
            client = redis.Redis.from_url(url, decode_responses=True)
        self.client = client
        self.namespace = namespace.strip(":")

    def _key(self, key: str) -> str:
        return f"{self.namespace}:lease:{key}"

    def acquire(self, key: str, owner: str, *, ttl_ms: int) -> bool:
        if ttl_ms <= 0:
            raise ValueError("lease ttl_ms must be positive")
        return bool(self.client.set(self._key(key), owner, nx=True, px=ttl_ms))

    def renew(self, key: str, owner: str, *, ttl_ms: int) -> bool:
        return bool(self.client.eval(_RENEW_SCRIPT, 1, self._key(key), owner, int(ttl_ms)))

    def release(self, key: str, owner: str) -> bool:
        return bool(self.client.eval(_RELEASE_SCRIPT, 1, self._key(key), owner))
