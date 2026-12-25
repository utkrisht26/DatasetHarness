"""MEDIA acquisition channel — open-internet media download and staging."""

from __future__ import annotations

from .channel import MediaChannel
from .composite import CompositeMediaProvider
from .provider import InMemoryMediaProvider, MediaHit, MediaProvider
from .staging import MediaStagingStore, StagedClip, StorageBudgetExceeded

__all__ = [
    "MediaChannel",
    "MediaProvider",
    "InMemoryMediaProvider",
    "CompositeMediaProvider",
    "MediaHit",
    "MediaStagingStore",
    "StagedClip",
    "StorageBudgetExceeded",
]
