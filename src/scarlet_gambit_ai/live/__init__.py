"""Real-time video / OBS stream parsing and AI decision advisor (Console & WebUI)."""

from scarlet_gambit_ai.live.advisor import LiveAIAdvisor, run_live_assistant
from scarlet_gambit_ai.live.stream import FrameStream
from scarlet_gambit_ai.live.tracker import LiveStateTracker
from scarlet_gambit_ai.live.vision import FrameObservation, SceneType, VisionParser
from scarlet_gambit_ai.live.webui import LiveWebController, run_web_assistant

__all__ = [
    "FrameObservation",
    "FrameStream",
    "LiveAIAdvisor",
    "LiveStateTracker",
    "LiveWebController",
    "SceneType",
    "VisionParser",
    "run_live_assistant",
    "run_web_assistant",
]
