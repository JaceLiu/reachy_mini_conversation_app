from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import time
import uuid
from typing import Any, Final, Optional

import gradio as gr
import numpy as np
from fastrtc import AdditionalOutputs, audio_to_int16, wait_for_item
from numpy.typing import NDArray
from scipy.signal import resample
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedError

from reachy_mini_conversation_app.config import GLM_BACKEND, config, get_default_voice_for_backend
from reachy_mini_conversation_app.conversation_handler import ConversationHandler
from reachy_mini_conversation_app.prompts import get_session_instructions, get_session_voice
from reachy_mini_conversation_app.tools.background_tool_manager import (
    BackgroundToolManager,
    ToolCallRoutine,
    ToolNotification,
)
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies, get_active_tool_specs


logger = logging.getLogger(__name__)

GLM_INPUT_SAMPLE_RATE: Final[int] = 16000
GLM_OUTPUT_SAMPLE_RATE: Final[int] = 24000
GLM_INPUT_AUDIO_FORMAT: Final[str] = "pcm16"
GLM_WEBSOCKET_URL: Final[str] = "wss://open.bigmodel.cn/api/paas/v4/realtime"
GLM_AUDIO_APPEND_INTERVAL_SECONDS: Final[float] = 0.10
GLM_AUDIO_APPEND_MAX_BYTES: Final[int] = 3200
GLM_SERVER_VAD_THRESHOLD: Final[float] = 0.65
GLM_SERVER_VAD_PREFIX_PADDING_MS: Final[int] = 300
GLM_SERVER_VAD_SILENCE_DURATION_MS: Final[int] = 500
GLM_TRANSCRIPTION_MODEL: Final[str] = "glm-4-voice"
GLM_LOCAL_SILENCE_RMS_THRESHOLD: Final[float] = 0.015
GLM_LOCAL_SILENCE_TIMEOUT_SECONDS: Final[float] = 0.90
GLM_LOCAL_SPEECH_WATCHDOG_INTERVAL_SECONDS: Final[float] = 0.10
GLM_REQUIRED_PLACEHOLDER_FIELD: Final[str] = "__glm_required"


class GlmRealtimeHandler(ConversationHandler):
    """Realtime handler for GLM Realtime websocket sessions."""

    BACKEND_PROVIDER = GLM_BACKEND
    SAMPLE_RATE = GLM_OUTPUT_SAMPLE_RATE
    REFRESH_CLIENT_ON_RECONNECT = True
    AUDIO_INPUT_COST_PER_1M = 0.0
    AUDIO_OUTPUT_COST_PER_1M = 0.0
    TEXT_INPUT_COST_PER_1M = 0.0
    TEXT_OUTPUT_COST_PER_1M = 0.0
    IMAGE_INPUT_COST_PER_1M = 0.0

    def __init__(
        self,
        deps: ToolDependencies,
        gradio_mode: bool = False,
        instance_path: Optional[str] = None,
        startup_voice: Optional[str] = None,
    ) -> None:
        super().__init__(
            expected_layout="mono",
            output_sample_rate=GLM_OUTPUT_SAMPLE_RATE,
            input_sample_rate=GLM_INPUT_SAMPLE_RATE,
        )
        self.deps = deps
        self.gradio_mode = gradio_mode
        self.instance_path = instance_path
        self._voice_override = (startup_voice or "").strip() or None
        self.client: Any = None
        self.connection: Any = None
        self.output_queue: asyncio.Queue[tuple[int, NDArray[np.int16]] | AdditionalOutputs] = asyncio.Queue()
        self.last_activity_time = asyncio.get_event_loop().time()
        self.start_time = asyncio.get_event_loop().time()
        self.is_idle_tool_call = False
        self.tool_manager = BackgroundToolManager()
        self._stop_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self._turn_user_done_at: float | None = None
        self._turn_first_audio_at: float | None = None
        self._last_response_created_at: float | None = None
        self._pending_user_transcript_chunks: list[str] = []
        self._pending_assistant_transcript_chunks: list[str] = []
        self._pending_assistant_text_chunks: list[str] = []
        self._last_assistant_message: str | None = None
        self._current_response_id: str | None = None
        self._reconnect_requested = False
        self._realtime_connect_headers: dict[str, str] = {}
        self._realtime_connect_query: dict[str, str] = {}
        self._current_voice: str = self.get_current_voice()
        self._pending_responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._response_done_event = asyncio.Event()
        self._response_done_event.set()
        self._response_started_or_rejected_event = asyncio.Event()
        self._last_response_rejected = False
        self._response_sender_task: asyncio.Task[None] | None = None
        self._audio_sender_task: asyncio.Task[None] | None = None
        self._audio_flush_event = asyncio.Event()
        self._pending_audio_buffer = bytearray()
        self._last_audio_append_sent_at = 0.0
        self._audio_send_lock = asyncio.Lock()
        self._server_speech_active = False
        self._last_local_voice_at = 0.0
        self._manual_turn_commit_sent = False
        self._local_speech_watchdog_task: asyncio.Task[None] | None = None

    def copy(self) -> "GlmRealtimeHandler":
        return GlmRealtimeHandler(
            self.deps,
            self.gradio_mode,
            self.instance_path,
            startup_voice=self._voice_override,
        )

    def _mark_activity(self, reason: str) -> None:
        self.last_activity_time = asyncio.get_event_loop().time()
        logger.debug("last activity time updated to %s (%s)", self.last_activity_time, reason)

    async def _emit_assistant_message_once(self, content: str, source_event: str) -> None:
        normalized = content.strip()
        if not normalized:
            return
        if normalized == self._last_assistant_message:
            logger.debug("Skipping duplicate assistant message from %s", source_event)
            return
        self._last_assistant_message = normalized
        logger.info("GLM assistant reply (%s): %s", source_event, normalized)
        await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": normalized}))

    def _sanitize_tool_result(self, tool_name: str, tool_result: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "camera" and "b64_im" in tool_result:
            sanitized = dict(tool_result)
            sanitized.pop("b64_im", None)
            sanitized["image_attached"] = True
            return sanitized
        return tool_result

    @staticmethod
    def _strip_glm_placeholder_args(args_json_str: str | None) -> str:
        try:
            payload = json.loads(args_json_str or "{}")
        except Exception:
            return args_json_str or "{}"

        if not isinstance(payload, dict):
            return args_json_str or "{}"

        if GLM_REQUIRED_PLACEHOLDER_FIELD in payload:
            payload.pop(GLM_REQUIRED_PLACEHOLDER_FIELD, None)

        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _event_value(event: Any, key: str, default: Any = None) -> Any:
        if isinstance(event, dict):
            return event.get(key, default)
        return getattr(event, key, default)

    @staticmethod
    def _json_dumps(payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _decode_event(raw_event: Any) -> dict[str, Any]:
        if isinstance(raw_event, bytes):
            try:
                raw_event = raw_event.decode("utf-8")
            except Exception:
                return {}
        if not isinstance(raw_event, str):
            return {}
        try:
            payload = json.loads(raw_event)
        except Exception:
            return {}
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def _event_matches(cls, event_type: str, *candidates: str) -> bool:
        return event_type in candidates

    def _get_session_instructions(self) -> str:
        return get_session_instructions()

    def _get_session_voice(self, default: str | None = None) -> str:
        return get_session_voice(default)

    def _get_active_tool_specs(self) -> list[dict[str, Any]]:
        return get_active_tool_specs(self.deps)

    def get_current_voice(self) -> str:
        default_voice = get_default_voice_for_backend(self.BACKEND_PROVIDER)
        voice = self._voice_override or self._get_session_voice(default=default_voice)
        return (voice or default_voice).strip() or default_voice

    async def get_available_voices(self) -> list[str]:
        from reachy_mini_conversation_app.config import get_available_voices_for_backend

        return get_available_voices_for_backend(self.BACKEND_PROVIDER)

    async def apply_personality(self, profile: str | None) -> str:
        try:
            from reachy_mini_conversation_app.config import set_custom_profile

            set_custom_profile(profile)
            self._current_voice = self.get_current_voice()
            if self.connection is not None:
                await self._restart_session()
                return "Applied personality and restarted GLM session."
            return "Applied personality. Will take effect on next connection."
        except Exception as e:
            logger.error("Error applying personality '%s': %s", profile, e)
            return f"Failed to apply personality: {e}"

    async def change_voice(self, voice: str) -> str:
        self._voice_override = voice.strip() or None
        self._current_voice = self.get_current_voice()
        if self.connection is not None:
            try:
                await self._restart_session()
                return f"Voice changed to {self._current_voice}."
            except Exception as e:
                logger.warning("Failed to restart GLM session for voice change: %s", e)
                return "Voice change failed. Will take effect on next connection."
        return "Voice changed. Will take effect on next connection."

    def _build_tool_specs(self) -> list[dict[str, Any]]:
        return [self._sanitize_tool_spec_for_glm(spec) for spec in self._get_active_tool_specs()]

    @classmethod
    def _default_property_description(cls, property_name: str, schema: dict[str, Any]) -> str:
        enum_values = schema.get("enum")
        if isinstance(enum_values, list) and enum_values:
            choices = ", ".join(str(value) for value in enum_values)
            return f"Allowed values for {property_name}: {choices}."

        property_type = str(schema.get("type") or "").strip().lower()
        if property_type == "boolean":
            return f"Whether to enable {property_name}."
        if property_type == "integer":
            return f"Integer value for {property_name}."
        if property_type == "number":
            return f"Numeric value for {property_name}."
        return f"Value for {property_name}."

    @classmethod
    def _sanitize_json_schema_for_glm(
        cls,
        schema: dict[str, Any],
        *,
        property_name: str | None = None,
    ) -> dict[str, Any]:
        sanitized: dict[str, Any] = {}
        for key, value in schema.items():
            if key == "properties" and isinstance(value, dict):
                sanitized[key] = {
                    child_name: (
                        cls._sanitize_json_schema_for_glm(child_schema, property_name=child_name)
                        if isinstance(child_schema, dict)
                        else child_schema
                    )
                    for child_name, child_schema in value.items()
                }
            elif isinstance(value, dict):
                sanitized[key] = cls._sanitize_json_schema_for_glm(value, property_name=key)
            elif isinstance(value, list):
                sanitized[key] = [
                    cls._sanitize_json_schema_for_glm(item, property_name=property_name)
                    if isinstance(item, dict)
                    else item
                    for item in value
                ]
            else:
                sanitized[key] = value

        schema_type = str(sanitized.get("type") or "").strip().lower()
        if schema_type == "object":
            properties = sanitized.get("properties")
            if isinstance(properties, dict):
                for child_name, child_schema in list(properties.items()):
                    if not isinstance(child_schema, dict):
                        continue
                    if not str(child_schema.get("description") or "").strip():
                        child_schema["description"] = cls._default_property_description(child_name, child_schema)
                required = sanitized.get("required")
                if required is None:
                    sanitized["required"] = []
                elif isinstance(required, tuple):
                    sanitized["required"] = list(required)
                elif isinstance(required, list):
                    sanitized["required"] = required
                else:
                    sanitized["required"] = []

                if not sanitized["required"]:
                    properties[GLM_REQUIRED_PLACEHOLDER_FIELD] = {
                        "type": "boolean",
                        "description": "Internal placeholder required by the GLM tool schema. Always set this to true.",
                    }
                    sanitized["required"] = [GLM_REQUIRED_PLACEHOLDER_FIELD]

        if property_name and not str(sanitized.get("description") or "").strip():
            sanitized["description"] = cls._default_property_description(property_name, sanitized)

        return sanitized

    @classmethod
    def _sanitize_tool_spec_for_glm(cls, spec: dict[str, Any]) -> dict[str, Any]:
        sanitized = dict(spec)
        parameters = sanitized.get("parameters")
        if isinstance(parameters, dict):
            sanitized["parameters"] = cls._sanitize_json_schema_for_glm(parameters)
        return sanitized

    def _build_session_update(self) -> dict[str, Any]:
        return {
            "type": "session.update",
            "session": {
                "model": config.MODEL_NAME,
                "modalities": ["audio", "text"],
                "instructions": self._get_session_instructions(),
                "voice": self.get_current_voice(),
                "input_audio_format": GLM_INPUT_AUDIO_FORMAT,
                "output_audio_format": "pcm",
                "input_audio_noise_reduction": {"type": "far_field"},
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": GLM_SERVER_VAD_THRESHOLD,
                    "prefix_padding_ms": GLM_SERVER_VAD_PREFIX_PADDING_MS,
                    "silence_duration_ms": GLM_SERVER_VAD_SILENCE_DURATION_MS,
                    "create_response": True,
                    "interrupt_response": True,
                },
                "tools": self._build_tool_specs(),
                "beta_fields": {
                    "chat_mode": "audio",
                    "tts_source": "e2e",
                    "auto_search": False,
                },
            },
        }

    def _build_transcription_session_update(self) -> dict[str, Any]:
        return {
            "type": "transcription_session.update",
            "session": {
                "input_audio_format": GLM_INPUT_AUDIO_FORMAT,
                "input_audio_noise_reduction": {"type": "far_field"},
                "modalities": ["text", "audio"],
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": GLM_SERVER_VAD_THRESHOLD,
                    "prefix_padding_ms": GLM_SERVER_VAD_PREFIX_PADDING_MS,
                    "silence_duration_ms": GLM_SERVER_VAD_SILENCE_DURATION_MS,
                    "create_response": True,
                    "interrupt_response": True,
                },
            },
        }

    @staticmethod
    def _build_client_event(event_type: str, **extra_fields: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event_id": str(uuid.uuid4()),
            "client_timestamp": int(time.time() * 1000),
            "type": event_type,
        }
        payload.update(extra_fields)
        return payload

    def _cancel_local_speech_watchdog(self) -> None:
        task = self._local_speech_watchdog_task
        if task is None:
            return
        if task is not asyncio.current_task():
            task.cancel()
            self._local_speech_watchdog_task = None

    def _start_local_speech_watchdog(self) -> None:
        task = self._local_speech_watchdog_task
        if task is not None and not task.done():
            return
        self._local_speech_watchdog_task = asyncio.create_task(
            self._local_speech_watchdog_loop(),
            name="glm-local-speech-watchdog",
        )

    async def _local_speech_watchdog_loop(self) -> None:
        try:
            while not self._stop_event.is_set() and self._server_speech_active and not self._manual_turn_commit_sent:
                await asyncio.sleep(GLM_LOCAL_SPEECH_WATCHDOG_INTERVAL_SECONDS)
                if not self._server_speech_active or self._manual_turn_commit_sent or self.connection is None:
                    return
                silence_duration = asyncio.get_event_loop().time() - self._last_local_voice_at
                if silence_duration >= GLM_LOCAL_SILENCE_TIMEOUT_SECONDS:
                    await self._force_commit_and_trigger_response("local_silence_timeout")
                    return
        except asyncio.CancelledError:
            return
        finally:
            if asyncio.current_task() is self._local_speech_watchdog_task:
                self._local_speech_watchdog_task = None

    async def _force_commit_and_trigger_response(self, reason: str) -> None:
        if self.connection is None or self._manual_turn_commit_sent:
            return

        self._manual_turn_commit_sent = True
        self._server_speech_active = False

        try:
            await self._flush_pending_audio(force=True)
            await self.connection.send(self._json_dumps(self._build_client_event("input_audio_buffer.commit")))
            logger.info("GLM fallback: sent input_audio_buffer.commit (%s)", reason)
        except Exception as e:
            self._manual_turn_commit_sent = False
            logger.warning("GLM fallback commit failed (%s): %s", reason, e)
            return

        await self._safe_response_create()
        logger.info("GLM fallback: queued response.create (%s)", reason)

    async def _persisted_credentials(self) -> None:
        api_key = (config.ZAI_API_KEY or "").strip()
        if not api_key:
            logger.warning("ZAI_API_KEY missing. Proceeding with a placeholder (tests/offline).")

    def _open_connection(self) -> Any:
        headers = {"Authorization": f"Bearer {(config.ZAI_API_KEY or '').strip() or 'DUMMY'}"}
        self._realtime_connect_headers = headers
        self._realtime_connect_query = {}
        return ws_connect(
            GLM_WEBSOCKET_URL,
            additional_headers=headers,
            ping_interval=20,
            ping_timeout=20,
            close_timeout=10,
        )

    async def _restart_session(self) -> None:
        self._reconnect_requested = True
        if self.connection is not None:
            try:
                await self.connection.close()
            except Exception:
                pass
        self._audio_flush_event.clear()
        self._pending_audio_buffer.clear()
        self._last_audio_append_sent_at = 0.0

    async def _safe_response_create(self, **kwargs: Any) -> None:
        await self._pending_responses.put(kwargs)

    async def _response_sender_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                kwargs = await self._pending_responses.get()
            except asyncio.CancelledError:
                return

            sent = False
            attempts = 0
            while not sent and not self._stop_event.is_set() and self.connection is not None:
                try:
                    await asyncio.wait_for(self._response_done_event.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    self._response_done_event.set()

                self._last_response_rejected = False
                self._response_started_or_rejected_event.clear()
                payload = {"type": "response.create", **kwargs}
                try:
                    await self.connection.send(self._json_dumps(payload))
                except Exception as e:
                    logger.debug("GLM response.create send failed: %s", e)
                    self._response_done_event.set()
                    break

                try:
                    await asyncio.wait_for(self._response_started_or_rejected_event.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for GLM response.created or rejection")

                if self._last_response_rejected:
                    attempts += 1
                    if attempts >= 5:
                        logger.debug("GLM response.create rejected %d times; giving up", attempts)
                        break
                    await asyncio.sleep(0.5)
                    continue

                try:
                    await asyncio.wait_for(self._response_done_event.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    self._response_done_event.set()
                sent = True

    async def _flush_pending_audio(self, *, force: bool = False) -> None:
        if self.connection is None:
            return

        async with self._audio_send_lock:
            if self.connection is None or not self._pending_audio_buffer:
                return

            now = asyncio.get_event_loop().time()
            if not force and self._last_audio_append_sent_at:
                elapsed = now - self._last_audio_append_sent_at
                if elapsed < GLM_AUDIO_APPEND_INTERVAL_SECONDS:
                    return

            payload = bytes(self._pending_audio_buffer)
            try:
                await self.connection.send(
                    self._json_dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(payload).decode("utf-8"),
                        }
                    )
                )
            except Exception as e:
                logger.debug("Dropping buffered audio: session not ready (%s)", e)
                return

            self._pending_audio_buffer.clear()
            self._last_audio_append_sent_at = now

    async def _audio_sender_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._audio_flush_event.wait(),
                    timeout=GLM_AUDIO_APPEND_INTERVAL_SECONDS,
                )
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                return

            self._audio_flush_event.clear()
            if self.connection is None:
                continue
            if not self._pending_audio_buffer:
                continue

            now = asyncio.get_event_loop().time()
            if self._last_audio_append_sent_at:
                elapsed = now - self._last_audio_append_sent_at
                if elapsed < GLM_AUDIO_APPEND_INTERVAL_SECONDS:
                    try:
                        await asyncio.wait_for(
                            self._stop_event.wait(),
                            timeout=GLM_AUDIO_APPEND_INTERVAL_SECONDS - elapsed,
                        )
                    except asyncio.TimeoutError:
                        pass
                    except asyncio.CancelledError:
                        return

            await self._flush_pending_audio(force=False)

    async def _handle_tool_call(self, event: Any) -> None:
        tool_name = self._event_value(event, "name")
        args_json_str = self._strip_glm_placeholder_args(self._event_value(event, "arguments") or "{}")
        call_id = str(self._event_value(event, "call_id") or self._event_value(event, "id") or uuid.uuid4())
        if not isinstance(tool_name, str):
            return

        bg_tool = await self.tool_manager.start_tool(
            call_id=call_id,
            tool_call_routine=ToolCallRoutine(
                tool_name=tool_name,
                args_json_str=args_json_str,
                deps=self.deps,
            ),
            is_idle_tool_call=self.is_idle_tool_call,
        )
        await self.output_queue.put(
            AdditionalOutputs(
                {
                    "role": "assistant",
                    "content": f"Used tool {tool_name} with args {args_json_str}. Tool ID: {bg_tool.tool_id}",
                }
            )
        )

    async def _handle_tool_result(self, bg_tool: ToolNotification) -> None:
        if bg_tool.error is not None:
            tool_result: dict[str, Any] = {"error": bg_tool.error}
        elif bg_tool.result is not None:
            tool_result = bg_tool.result
        else:
            tool_result = {"error": "No result returned from tool execution"}

        if self.connection is None:
            logger.warning("Connection closed during tool '%s' execution", bg_tool.tool_name)
            return

        try:
            sanitized_result = (
                self._sanitize_tool_result(bg_tool.tool_name, tool_result)
                if isinstance(tool_result, dict)
                else tool_result
            )
            self._mark_activity("tool_result_ready")
            await self.connection.send(
                self._json_dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": bg_tool.id,
                            "output": json.dumps(sanitized_result, ensure_ascii=False),
                        },
                    }
                )
            )

            await self.output_queue.put(
                AdditionalOutputs(
                    {
                        "role": "assistant",
                        "content": json.dumps(sanitized_result),
                        "metadata": {"title": f"Used tool {bg_tool.tool_name}", "status": "done"},
                    }
                )
            )

            if bg_tool.tool_name == "camera" and self.deps.camera_worker is not None:
                frame = self.deps.camera_worker.get_latest_frame()
                if frame is not None:
                    rgb_frame = frame[:, :, ::-1].copy() if frame.ndim == 3 and frame.shape[-1] == 3 else frame
                    await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": gr.Image(value=rgb_frame)}))

            if not bg_tool.is_idle_tool_call:
                await self._safe_response_create()
        except Exception as e:
            logger.warning("Error sending tool result to GLM: %s", e)

    async def _handle_event(self, event: Any) -> None:
        event_type = self._event_value(event, "type", "")
        logger.debug("GLM event: %s", event_type)

        if event_type == "input_audio_buffer.committed":
            self._mark_activity("input_audio_committed")
            self._server_speech_active = False
            self._cancel_local_speech_watchdog()
            logger.info("GLM event: input_audio_buffer.committed")

        elif event_type == "session.created":
            logger.info("GLM event: session.created")

        elif event_type == "session.updated":
            logger.info("GLM event: session.updated")

        elif event_type == "transcription_session.updated":
            logger.info("GLM event: transcription_session.updated")

        elif event_type == "conversation.item.created":
            self._mark_activity("conversation_item_created")
            logger.info("GLM event: conversation.item.created")

        elif event_type == "input_audio_buffer.speech_started":
            self._mark_activity("user_speech_started")
            self._turn_user_done_at = None
            self._turn_first_audio_at = None
            self._server_speech_active = True
            self._manual_turn_commit_sent = False
            self._last_local_voice_at = asyncio.get_event_loop().time()
            self._start_local_speech_watchdog()
            logger.info("GLM event: input_audio_buffer.speech_started")
            self.deps.movement_manager.set_listening(True)
            if hasattr(self, "_clear_queue") and callable(self._clear_queue):
                self._clear_queue()
            if self.deps.head_wobbler is not None:
                self.deps.head_wobbler.reset()

        elif event_type == "input_audio_buffer.speech_stopped":
            self._mark_activity("user_speech_stopped")
            self._server_speech_active = False
            self._cancel_local_speech_watchdog()
            logger.info("GLM event: input_audio_buffer.speech_stopped")
            self.deps.movement_manager.set_listening(False)

        elif event_type == "conversation.item.input_audio_transcription.completed":
            transcript = str(self._event_value(event, "transcript", "") or "").strip()
            self._mark_activity("user_transcription_completed")
            self._server_speech_active = False
            self._cancel_local_speech_watchdog()
            self._last_assistant_message = None
            logger.info("GLM event: conversation.item.input_audio_transcription.completed | transcript=%s", transcript)
            self.deps.movement_manager.set_listening(False)
            if transcript:
                self._turn_user_done_at = time.perf_counter()
                await self.output_queue.put(AdditionalOutputs({"role": "user", "content": transcript}))

        elif event_type == "response.created":
            self._mark_activity("response_created")
            response = self._event_value(event, "response")
            response_id = None
            if isinstance(response, dict):
                response_id = response.get("id")
            self._current_response_id = str(response_id or self._event_value(event, "response_id", "") or "")
            self._last_response_created_at = time.perf_counter()
            self._server_speech_active = False
            self._cancel_local_speech_watchdog()
            logger.info("GLM event: response.created | response_id=%s", self._current_response_id)
            self._response_done_event.clear()
            self._response_started_or_rejected_event.set()

        elif self._event_matches(event_type, "response.audio.delta", "response.output_audio.delta"):
            payload = self._event_value(event, "delta", "") or ""
            decoded = base64.b64decode(payload) if isinstance(payload, str) else bytes(payload)
            if decoded:
                audio_array = np.frombuffer(decoded, dtype=np.int16)
                if audio_array.size:
                    if self.gradio_mode and self.deps.head_wobbler is not None:
                        self.deps.head_wobbler.feed_pcm(audio_array.reshape(1, -1), GLM_OUTPUT_SAMPLE_RATE)
                    self._mark_activity("assistant_audio_delta")
                    if self._turn_user_done_at is not None and self._turn_first_audio_at is None:
                        self._turn_first_audio_at = time.perf_counter()
                        delta_ms = (self._turn_first_audio_at - self._turn_user_done_at) * 1000
                        logger.info("GLM turn latency: first audio delta %.0f ms after user transcript", delta_ms)
                    await self.output_queue.put((GLM_OUTPUT_SAMPLE_RATE, audio_array.reshape(1, -1)))

        elif self._event_matches(event_type, "response.audio.done", "response.output_audio.done"):
            logger.debug("GLM event: %s", event_type)
            if self.deps.head_wobbler is not None:
                self.deps.head_wobbler.request_reset_after_current_audio()

        elif self._event_matches(event_type, "response.audio_transcript.done", "response.output_audio_transcript.done"):
            transcript = str(self._event_value(event, "transcript", "") or "").strip()
            if transcript:
                await self._emit_assistant_message_once(transcript, event_type)

        elif self._event_matches(event_type, "response.audio_transcript.delta", "response.output_audio_transcript.delta"):
            delta = str(self._event_value(event, "delta", "") or "")
            if delta:
                self._pending_assistant_transcript_chunks.append(delta)
                logger.debug("GLM event: %s | delta=%s", event_type, delta if len(delta) < 120 else delta[:120] + "...")

        elif self._event_matches(event_type, "response.text.delta", "response.output_text.delta"):
            delta = str(self._event_value(event, "delta", "") or "")
            if delta:
                self._pending_assistant_text_chunks.append(delta)
                logger.debug("GLM event: %s | delta=%s", event_type, delta if len(delta) < 120 else delta[:120] + "...")

        elif self._event_matches(event_type, "response.text.done", "response.output_text.done"):
            text = str(self._event_value(event, "text", "") or "").strip()
            if not text and self._pending_assistant_text_chunks:
                text = "".join(self._pending_assistant_text_chunks).strip()
            self._pending_assistant_text_chunks.clear()
            if text:
                await self._emit_assistant_message_once(text, event_type)

        elif event_type == "response.output_item.added":
            item = self._event_value(event, "item")
            logger.debug("GLM event: response.output_item.added | item_type=%s", self._event_value(item, "type"))

        elif event_type == "response.output_item.done":
            item = self._event_value(event, "item")
            logger.debug("GLM event: response.output_item.done | item_type=%s", self._event_value(item, "type"))

        elif event_type == "response.function_call_arguments.done":
            await self._handle_tool_call(event)

        elif event_type == "response.done":
            self.is_idle_tool_call = False
            response = self._event_value(event, "response")
            status = self._event_value(response, "status")
            usage = self._event_value(response, "usage")
            logger.info("GLM event: response.done | status=%s usage=%s", status, usage)
            self._response_done_event.set()
            self._response_started_or_rejected_event.set()

        elif event_type == "error":
            err = self._event_value(event, "error")
            msg = self._event_value(err, "message") or str(err) or "unknown error"
            code = self._event_value(err, "code", "") or self._event_value(err, "type", "")
            if code == "conversation_already_has_active_response":
                self._last_response_rejected = True
                self._response_started_or_rejected_event.set()
            elif "input_audio_buffer.commit" in msg and (
                "buffer" in msg.lower() or "有效音频" in msg or "empty" in msg.lower()
            ):
                self._response_started_or_rejected_event.set()
                logger.warning("GLM commit fallback was ignored: %s", msg)
            elif "input_audio_buffer.append" in msg and "QPS" in msg:
                self._response_started_or_rejected_event.set()
                logger.warning("GLM audio append rate-limited: %s", msg)
            elif self.is_idle_tool_call and "API 调用参数有误" in msg:
                self.is_idle_tool_call = False
                self._response_started_or_rejected_event.set()
                self._response_done_event.set()
                logger.debug("GLM idle response rejected: %s", msg)
            else:
                self._response_started_or_rejected_event.set()
                logger.error("GLM realtime error: %s", msg)
                await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": f"[error] {msg}"}))

        elif event_type == "heartbeat":
            self._mark_activity("heartbeat")

    async def start_up(self) -> None:
        await self._persisted_credentials()
        max_attempts = 3
        attempt = 1
        while not self._stop_event.is_set():
            self.client = self._open_connection()
            try:
                await self._run_session()
                if self._reconnect_requested and not self._stop_event.is_set():
                    self._reconnect_requested = False
                    continue
                return
            except ConnectionClosed as e:
                if self._reconnect_requested and not self._stop_event.is_set():
                    self._reconnect_requested = False
                    continue
                logger.warning("GLM websocket closed unexpectedly (attempt %d/%d): %s", attempt, max_attempts, e)
                if attempt < max_attempts:
                    delay = (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise
            finally:
                self.connection = None
                self._connected_event.clear()

    async def _run_session(self) -> None:
        async with self.client as connection:
            self.connection = connection
            await connection.send(self._json_dumps(self._build_session_update()))
            await connection.send(self._json_dumps(self._build_transcription_session_update()))
            self.tool_manager.start_up(tool_callbacks=[self._handle_tool_result])
            self._response_sender_task = asyncio.create_task(self._response_sender_loop(), name="glm-response-sender")
            self._audio_sender_task = asyncio.create_task(self._audio_sender_loop(), name="glm-audio-sender")
            self._connected_event.set()
            try:
                while not self._stop_event.is_set():
                    try:
                        raw_event = await connection.recv()
                    except ConnectionClosedError as e:
                        raise e
                    except ConnectionClosed as e:
                        raise e
                    except Exception as e:
                        raise e
                    if raw_event is None:
                        break
                    event_dict = self._decode_event(raw_event)
                    if not event_dict:
                        continue
                    await self._handle_event(event_dict)
            finally:
                if self._response_sender_task is not None:
                    self._response_sender_task.cancel()
                    try:
                        await self._response_sender_task
                    except asyncio.CancelledError:
                        pass
                    self._response_sender_task = None
                if self._audio_sender_task is not None:
                    self._audio_sender_task.cancel()
                    try:
                        await self._audio_sender_task
                    except asyncio.CancelledError:
                        pass
                    self._audio_sender_task = None
                self._cancel_local_speech_watchdog()
                await self.tool_manager.shutdown()

    async def receive(self, frame: tuple[int, NDArray[np.int16]]) -> None:
        if self.connection is None:
            return
        input_sample_rate, audio_frame = frame
        if audio_frame.ndim == 2:
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]
        audio_frame = np.asarray(audio_frame)
        if input_sample_rate != GLM_INPUT_SAMPLE_RATE:
            audio_frame = resample(audio_frame, int(len(audio_frame) * GLM_INPUT_SAMPLE_RATE / input_sample_rate))
        if audio_frame.dtype == np.int16:
            normalized_audio = audio_frame.astype(np.float32) / 32768.0
        else:
            normalized_audio = np.asarray(audio_frame, dtype=np.float32)
        normalized_audio = np.clip(normalized_audio, -1.0, 1.0)
        if self._server_speech_active and normalized_audio.size:
            rms = float(np.sqrt(np.mean(np.square(normalized_audio))))
            if rms >= GLM_LOCAL_SILENCE_RMS_THRESHOLD:
                self._last_local_voice_at = asyncio.get_event_loop().time()
        pcm16_audio = audio_to_int16(normalized_audio)
        self._pending_audio_buffer.extend(pcm16_audio.tobytes())
        self._audio_flush_event.set()

    async def emit(self) -> tuple[int, NDArray[np.int16]] | AdditionalOutputs | None:
        idle_duration = asyncio.get_event_loop().time() - self.last_activity_time
        if idle_duration > 15.0 and self.deps.movement_manager.is_idle():
            try:
                await self.send_idle_signal(idle_duration)
            except Exception as e:
                logger.warning("Idle signal skipped: %s", e)
                return None
            self.last_activity_time = asyncio.get_event_loop().time()
        return await wait_for_item(self.output_queue)  # type: ignore[no-any-return]

    async def shutdown(self) -> None:
        self._stop_event.set()
        self._cancel_local_speech_watchdog()
        self._audio_flush_event.set()
        try:
            await self._flush_pending_audio(force=True)
        except Exception:
            pass
        await self.tool_manager.shutdown()
        if self.connection is not None:
            try:
                await self.connection.close()
            except Exception:
                pass
            self.connection = None
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def format_timestamp(self) -> str:
        elapsed_seconds = asyncio.get_event_loop().time() - self.start_time
        return f"[{time.strftime('%Y-%m-%d %H:%M:%S')} | +{elapsed_seconds:.1f}s]"

    async def send_idle_signal(self, idle_duration: float) -> None:
        if self.connection is None:
            return
        self.is_idle_tool_call = True
        idle_prompt = (
            f"[Idle time update: {self.format_timestamp()} - No activity for {idle_duration:.1f}s] "
            "This is an internal idle tick, not a user message. Prefer exactly one silent idle tool call. "
            "If no movement is needed, call idle_do_nothing. Do not speak or emit text."
        )
        await self.connection.send(
            self._json_dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": idle_prompt,
                            }
                        ],
                    },
                }
            )
        )
        await self._safe_response_create()
