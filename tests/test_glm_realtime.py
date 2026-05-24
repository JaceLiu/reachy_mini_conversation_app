"""Behavior tests for the GLM realtime handler."""

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastrtc import AdditionalOutputs

import reachy_mini_conversation_app.glm_realtime as glm_mod
from reachy_mini_conversation_app.glm_realtime import (
    GLM_INPUT_SAMPLE_RATE,
    GLM_OUTPUT_SAMPLE_RATE,
    GlmRealtimeHandler,
)
from reachy_mini_conversation_app.tools.background_tool_manager import ToolNotification
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.tool_constants import ToolState


class _FakeConnection:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = asyncio.Queue()
        for event in events:
            self._events.put_nowait(json.dumps(event, ensure_ascii=False))
        self.sent_messages: list[dict[str, Any]] = []
        self.closed = False

    async def __aenter__(self) -> "_FakeConnection":
        return self

    async def __aexit__(self, *_args: Any) -> bool:
        return False

    async def recv(self) -> str | None:
        if self.closed and self._events.empty():
            raise StopAsyncIteration
        if self._events.empty():
            await asyncio.sleep(0)
            return None
        return await self._events.get()

    async def send(self, payload: str) -> None:
        self.sent_messages.append(json.loads(payload))

    async def close(self) -> None:
        self.closed = True


async def _wait_for_message_count(connection: _FakeConnection, count: int, timeout: float = 1.0) -> None:
    deadline = asyncio.get_event_loop().time() + timeout
    while len(connection.sent_messages) < count:
        if asyncio.get_event_loop().time() >= deadline:
            raise AssertionError(f"timed out waiting for {count} sent messages")
        await asyncio.sleep(0.01)


def _make_handler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    movement_manager: MagicMock | None = None,
    head_wobbler: MagicMock | None = None,
    camera_worker: MagicMock | None = None,
    startup_voice: str | None = None,
) -> GlmRealtimeHandler:
    monkeypatch.setattr(glm_mod, "get_session_instructions", lambda: "test instructions")
    monkeypatch.setattr(glm_mod, "get_session_voice", lambda default=None: "tongtong")
    monkeypatch.setattr(glm_mod, "get_active_tool_specs", lambda _: [{"type": "function", "name": "dance", "parameters": {}}])
    deps = ToolDependencies(
        reachy_mini=MagicMock(),
        movement_manager=movement_manager or MagicMock(),
        head_wobbler=head_wobbler,
        camera_worker=camera_worker,
    )
    return GlmRealtimeHandler(deps, startup_voice=startup_voice)


@pytest.mark.asyncio
async def test_glm_session_update_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """GLM session.update should match the configured protocol contract."""
    handler = _make_handler(monkeypatch)

    payload = handler._build_session_update()
    transcription_payload = handler._build_transcription_session_update()

    assert payload["type"] == "session.update"
    session = payload["session"]
    assert session["model"] == glm_mod.config.MODEL_NAME
    assert session["modalities"] == ["audio", "text"]
    assert session["voice"] == "tongtong"
    assert session["input_audio_format"] == glm_mod.GLM_INPUT_AUDIO_FORMAT
    assert session["output_audio_format"] == "pcm"
    assert session["input_audio_noise_reduction"] == {"type": "far_field"}
    assert session["turn_detection"] == {
        "type": "server_vad",
        "threshold": glm_mod.GLM_SERVER_VAD_THRESHOLD,
        "prefix_padding_ms": glm_mod.GLM_SERVER_VAD_PREFIX_PADDING_MS,
        "silence_duration_ms": glm_mod.GLM_SERVER_VAD_SILENCE_DURATION_MS,
        "create_response": True,
        "interrupt_response": True,
    }
    assert session["beta_fields"]["chat_mode"] == "audio"
    assert session["beta_fields"]["tts_source"] == "e2e"
    assert session["beta_fields"]["auto_search"] is False
    assert transcription_payload == {
        "type": "transcription_session.update",
        "session": {
            "input_audio_format": glm_mod.GLM_INPUT_AUDIO_FORMAT,
            "input_audio_noise_reduction": {"type": "far_field"},
            "modalities": ["text", "audio"],
            "turn_detection": {
                "type": "server_vad",
                "threshold": glm_mod.GLM_SERVER_VAD_THRESHOLD,
                "prefix_padding_ms": glm_mod.GLM_SERVER_VAD_PREFIX_PADDING_MS,
                "silence_duration_ms": glm_mod.GLM_SERVER_VAD_SILENCE_DURATION_MS,
                "create_response": True,
                "interrupt_response": True,
            },
        },
    }


@pytest.mark.asyncio
async def test_glm_receive_resamples_to_16k(monkeypatch: pytest.MonkeyPatch) -> None:
    """Input audio should be sent to GLM as 16 kHz PCM16 base64."""
    handler = _make_handler(monkeypatch)
    connection = _FakeConnection([])
    handler.connection = connection
    sender_task = asyncio.create_task(handler._audio_sender_loop())

    source = np.arange(480, dtype=np.int16).reshape(-1, 1)
    await handler.receive((48000, source))
    await _wait_for_message_count(connection, 1)

    assert len(connection.sent_messages) == 1
    sent = connection.sent_messages[0]
    assert sent["type"] == "input_audio_buffer.append"
    decoded = np.frombuffer(base64.b64decode(sent["audio"]), dtype=np.int16)
    assert decoded.size == int(len(source) * GLM_INPUT_SAMPLE_RATE / 48000)

    sender_task.cancel()
    await sender_task


@pytest.mark.asyncio
async def test_glm_receive_batches_multiple_frames_into_limited_append_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rapid mic frames should be batched instead of creating one append per frame."""
    handler = _make_handler(monkeypatch)
    connection = _FakeConnection([])
    handler.connection = connection
    sender_task = asyncio.create_task(handler._audio_sender_loop())

    source = np.arange(480, dtype=np.int16).reshape(-1, 1)
    for _ in range(6):
        await handler.receive((48000, source))

    await _wait_for_message_count(connection, 1)
    await asyncio.sleep(glm_mod.GLM_AUDIO_APPEND_INTERVAL_SECONDS / 2)

    assert len(connection.sent_messages) == 1
    sent = connection.sent_messages[0]
    decoded = np.frombuffer(base64.b64decode(sent["audio"]), dtype=np.int16)
    assert decoded.size == 6 * int(len(source) * GLM_INPUT_SAMPLE_RATE / 48000)

    sender_task.cancel()
    await sender_task


@pytest.mark.asyncio
async def test_glm_maps_transcription_and_audio_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speech, transcript, and audio events should map into queue outputs and motion state."""
    movement_manager = MagicMock()
    head_wobbler = MagicMock()
    handler = _make_handler(monkeypatch, movement_manager=movement_manager, head_wobbler=head_wobbler)

    audio_bytes = (np.arange(64, dtype=np.int16)).tobytes()
    events = [
        {"type": "input_audio_buffer.speech_started"},
        {"type": "input_audio_buffer.speech_stopped"},
        {"type": "conversation.item.input_audio_transcription.completed", "transcript": "你好"},
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.audio.delta", "delta": base64.b64encode(audio_bytes).decode("ascii")},
        {"type": "response.audio.done"},
        {"type": "response.audio_transcript.done", "transcript": "你好，我在。"},
        {"type": "response.done"},
    ]

    for event in events:
        await handler._handle_event(event)

    outputs = []
    while not handler.output_queue.empty():
        outputs.append(handler.output_queue.get_nowait())

    assert movement_manager.set_listening.call_args_list[0].args == (True,)
    assert movement_manager.set_listening.call_args_list[1].args == (False,)
    assert any(isinstance(output, tuple) and output[0] == GLM_OUTPUT_SAMPLE_RATE for output in outputs)
    text_messages = [
        message
        for output in outputs
        if isinstance(output, AdditionalOutputs)
        for message in output.args
    ]
    assert {"role": "user", "content": "你好"} in text_messages
    assert {"role": "assistant", "content": "你好，我在。"} in text_messages
    head_wobbler.request_reset_after_current_audio.assert_called_once()


@pytest.mark.asyncio
async def test_glm_tool_result_round_trip_queues_follow_up_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-idle GLM tool results should be written back as function_call_output and trigger response.create."""
    camera_worker = MagicMock()
    camera_worker.get_latest_frame.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
    handler = _make_handler(monkeypatch, camera_worker=camera_worker)
    connection = _FakeConnection([])
    handler.connection = connection
    sender_task = asyncio.create_task(handler._response_sender_loop())

    await handler._handle_tool_result(
        ToolNotification(
            id="call_1",
            tool_name="camera",
            is_idle_tool_call=False,
            status=ToolState.COMPLETED,
            result={"b64_im": base64.b64encode(b"jpeg").decode("ascii")},
        )
    )

    await asyncio.sleep(0)
    sender_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sender_task

    assert connection.sent_messages[0]["type"] == "conversation.item.create"
    assert connection.sent_messages[0]["item"]["type"] == "function_call_output"
    model_visible = json.loads(connection.sent_messages[0]["item"]["output"])
    assert model_visible == {"image_attached": True}
    assert any(message["type"] == "response.create" for message in connection.sent_messages[1:])

    outputs = []
    while not handler.output_queue.empty():
        outputs.append(handler.output_queue.get_nowait())
    assert any(
        isinstance(output, AdditionalOutputs)
        and any(isinstance(message.get("content"), str) for message in output.args)
        for output in outputs
    )


@pytest.mark.asyncio
async def test_glm_idle_signal_requires_function_only_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Idle turns should enqueue a tool-only response.create request."""
    handler = _make_handler(monkeypatch)
    connection = _FakeConnection([])
    handler.connection = connection
    sender_task = asyncio.create_task(handler._response_sender_loop())

    await handler.send_idle_signal(16.0)
    await asyncio.sleep(0)

    sender_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sender_task

    assert connection.sent_messages[0]["type"] == "conversation.item.create"
    assert connection.sent_messages[1]["type"] == "response.create"
    assert "response" not in connection.sent_messages[1]
    idle_text = connection.sent_messages[0]["item"]["content"][0]["text"]
    assert "Prefer exactly one silent idle tool call" in idle_text
    assert "Do not speak or emit text." in idle_text


@pytest.mark.asyncio
async def test_glm_idle_parameter_error_is_suppressed_from_user_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Known idle-only GLM parameter errors should not surface as assistant-visible errors."""
    handler = _make_handler(monkeypatch)
    handler.is_idle_tool_call = True
    handler._response_done_event.clear()
    handler._response_started_or_rejected_event.clear()

    await handler._handle_event(
        {
            "type": "error",
            "error": {
                "message": "API 调用参数有误，请检查文档。",
            },
        }
    )

    assert handler.is_idle_tool_call is False
    assert handler._response_done_event.is_set()
    assert handler._response_started_or_rejected_event.is_set()
    assert handler.output_queue.empty()


@pytest.mark.asyncio
async def test_glm_apply_personality_preserves_manual_voice_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Applying a profile should keep the current manual GLM voice override."""
    handler = _make_handler(monkeypatch, startup_voice="tongtong")
    handler.connection = object()
    handler._voice_override = "xiaochen"
    restart = AsyncMock()
    monkeypatch.setattr(handler, "_restart_session", restart)
    monkeypatch.setattr("reachy_mini_conversation_app.config.set_custom_profile", lambda _profile: None)

    status = await handler.apply_personality("example")

    assert status == "Applied personality and restarted GLM session."
    assert handler.get_current_voice() == "xiaochen"
    restart.assert_awaited_once()


@pytest.mark.asyncio
async def test_glm_error_marks_rejected_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Active-response rejections should wake the response sender for retry."""
    handler = _make_handler(monkeypatch)

    await handler._handle_event(
        {
            "type": "error",
            "error": {
                "code": "conversation_already_has_active_response",
                "message": "response already active",
            },
        }
    )

    assert handler._last_response_rejected is True
    assert handler._response_started_or_rejected_event.is_set()


@pytest.mark.asyncio
async def test_glm_local_silence_watchdog_commits_and_requests_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """If server VAD never emits speech_stopped, local silence should force commit and response."""
    handler = _make_handler(monkeypatch)
    connection = _FakeConnection([])
    handler.connection = connection
    sender_task = asyncio.create_task(handler._response_sender_loop())

    await handler._handle_event({"type": "input_audio_buffer.speech_started"})
    handler._last_local_voice_at = asyncio.get_event_loop().time() - (glm_mod.GLM_LOCAL_SILENCE_TIMEOUT_SECONDS + 0.2)
    await handler._force_commit_and_trigger_response("test")
    await asyncio.sleep(0)

    assert any(message["type"] == "input_audio_buffer.commit" for message in connection.sent_messages)
    assert any(message["type"] == "response.create" for message in connection.sent_messages)

    sender_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sender_task


@pytest.mark.asyncio
async def test_glm_sanitizes_tool_specs_for_bigmodel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool specs should be normalized to avoid BigModel schema validation errors."""
    handler = _make_handler(monkeypatch)
    monkeypatch.setattr(
        glm_mod,
        "get_active_tool_specs",
        lambda _deps: [
            {
                "type": "function",
                "name": "dance",
                "description": "Play a named or random dance move once (or repeat). Non-blocking.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "move": {"type": "string"},
                        "repeat": {"type": "integer"},
                    },
                    "required": [],
                },
            },
            {
                "type": "function",
                "name": "move_head",
                "description": "Move your head in a given direction: left, right, up, down or front.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["left", "right", "up", "down", "front"]},
                    },
                    "required": ["direction"],
                },
            },
        ],
    )

    tool_specs = handler._build_tool_specs()

    dance_spec = next(spec for spec in tool_specs if spec["name"] == "dance")
    move_head_spec = next(spec for spec in tool_specs if spec["name"] == "move_head")

    assert dance_spec["parameters"]["required"] == ["__glm_required"]
    assert dance_spec["parameters"]["properties"]["move"]["description"]
    assert dance_spec["parameters"]["properties"]["repeat"]["description"]
    assert "__glm_required" in dance_spec["parameters"]["properties"]
    assert move_head_spec["parameters"]["properties"]["direction"]["description"]
    assert "description" not in dance_spec["parameters"]["properties"]
    assert "description" not in move_head_spec["parameters"]["properties"]


@pytest.mark.asyncio
async def test_glm_strips_placeholder_required_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    """The GLM placeholder required field should not leak into tool execution args."""
    handler = _make_handler(monkeypatch)
    assert handler._strip_glm_placeholder_args('{"__glm_required": true, "x": 1}') == '{"x": 1}'
