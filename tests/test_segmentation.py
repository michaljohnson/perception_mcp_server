"""Tests for ``segment_objects`` against a fake rosbridge.

The segmentation node publishes /segmentation_status and /segmented_pointcloud
latched, so every new subscriber first receives the previous run's result.
The fake bridge replays that latched message on subscribe and delivers the new
run's messages only after the prompt was published.
"""

import json
import threading
from typing import Any, Dict, List, Optional
from unittest.mock import Mock

import numpy as np
import pytest
import websocket
from fastmcp import Client, FastMCP

from perception_mcp.tools.segmentation import register_segmentation_tools

STATUS = "/segmentation_status"
CLOUD = "/segmented_pointcloud"


def _cloud(stamp_sec: int, marker: float) -> Dict[str, Any]:
    return {"header": {"stamp": {"sec": stamp_sec, "nanosec": 0}}, "marker": marker}


class FakeBridge:
    """Latched messages per topic, and the messages of the run the prompt starts."""

    def __init__(
        self,
        latched: Dict[str, Dict[str, Any]],
        run: Dict[str, List[Dict[str, Any]]],
    ) -> None:
        self.latched = latched
        self.run = run
        self.published = threading.Event()

    def socket(self, *_args: Any, **_kwargs: Any) -> "FakeSocket":
        return FakeSocket(self)


class FakeSocket:
    def __init__(self, bridge: FakeBridge) -> None:
        self.bridge = bridge
        self.timeout: Optional[float] = None
        self.topic: Optional[str] = None
        self.queue: List[Dict[str, Any]] = []
        self.run_loaded = False

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def send(self, raw: str) -> None:
        msg = json.loads(raw)
        if msg["op"] == "subscribe":
            self.topic = msg["topic"]
            if self.topic in self.bridge.latched:
                self.queue.append(self.bridge.latched[self.topic])
        elif msg["op"] == "publish":
            self.bridge.published.set()

    def recv(self) -> str:
        if not self.queue and not self.run_loaded:
            if not self.bridge.published.wait(self.timeout or 5.0):
                raise websocket.WebSocketTimeoutException("no message")
            self.queue.extend(self.bridge.run.get(self.topic, []))
            self.run_loaded = True
        if not self.queue:
            raise websocket.WebSocketTimeoutException("no message")
        return json.dumps({"op": "publish", "topic": self.topic, "msg": self.queue.pop(0)})

    def close(self) -> None:
        pass


@pytest.fixture
def ws_manager() -> Mock:
    ws = Mock()
    ws.url = "ws://fake"
    # The cloud's marker becomes its single point, so a test can tell clouds apart.
    ws._parse_pointcloud.side_effect = lambda msg: (
        np.array([[msg["marker"], 0.0, 0.0]]), None, "arm_camera_color_optical_frame"
    )
    ws.send_action_goal.return_value = {
        "transform": {"transform": {
            "translation": {"x": 0.0, "y": 0.0, "z": 0.0},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }}
    }
    return ws


async def _segment(bridge: FakeBridge, ws: Mock, cache: Dict[str, Any], monkeypatch) -> Dict[str, Any]:
    monkeypatch.setattr(websocket, "create_connection", bridge.socket)
    ws._ensure_connected.return_value = bridge.socket()
    mcp = FastMCP("test-segmentation")
    register_segmentation_tools(mcp, ws, cache)
    async with Client(mcp) as client:
        result = await client.call_tool("segment_objects", {"prompt": "cube", "timeout": 3.0})
        raw = result.content[0].text if result.content else result.data
        return json.loads(raw) if isinstance(raw, str) else raw


class TestLatchedStatus:
    async def test_old_success_does_not_hide_a_new_miss(self, ws_manager, monkeypatch) -> None:
        bridge = FakeBridge(
            latched={STATUS: {"data": "SUCCESS"}, CLOUD: _cloud(1, 1.0)},
            run={STATUS: [{"data": "SEGMENTING"}, {"data": "NO_OBJECTS_FOUND"}]},
        )
        cache: Dict[str, Any] = {"points": np.array([[9.0, 0.0, 0.0]]), "frame_id": "old"}

        result = await _segment(bridge, ws_manager, cache, monkeypatch)

        assert result["status"] == "NO_OBJECTS_FOUND"
        assert cache == {}

    async def test_old_miss_does_not_hide_a_new_success(self, ws_manager, monkeypatch) -> None:
        bridge = FakeBridge(
            latched={STATUS: {"data": "NO_OBJECTS_FOUND"}, CLOUD: _cloud(1, 1.0)},
            run={STATUS: [{"data": "SEGMENTING"}, {"data": "SUCCESS"}], CLOUD: [_cloud(2, 2.0)]},
        )
        cache: Dict[str, Any] = {}

        result = await _segment(bridge, ws_manager, cache, monkeypatch)

        assert result["status"] == "SUCCESS"
        assert cache["points"][0][0] == 2.0

    async def test_late_old_error_is_not_taken_for_this_run(self, ws_manager, monkeypatch) -> None:
        # A previous run's error arriving after the drain, before this run's messages.
        bridge = FakeBridge(
            latched={},
            run={
                STATUS: [
                    {"data": "ERROR: Server timeout"},
                    {"data": "SEGMENTING"},
                    {"data": "SUCCESS"},
                ],
                CLOUD: [_cloud(2, 2.0)],
            },
        )
        cache: Dict[str, Any] = {}

        result = await _segment(bridge, ws_manager, cache, monkeypatch)

        assert result["status"] == "SUCCESS"
        assert cache["points"][0][0] == 2.0

    async def test_node_error_without_segmenting_is_returned(self, ws_manager, monkeypatch) -> None:
        bridge = FakeBridge(
            latched={STATUS: {"data": "SUCCESS"}},
            run={STATUS: [{"data": "ERROR: No image"}]},
        )

        result = await _segment(bridge, ws_manager, {}, monkeypatch)

        assert result["status"] == "ERROR: No image"


class TestMissingCloud:
    async def test_success_without_new_cloud_is_an_error(self, ws_manager, monkeypatch) -> None:
        bridge = FakeBridge(
            latched={CLOUD: _cloud(1, 1.0)},
            run={STATUS: [{"data": "SEGMENTING"}, {"data": "SUCCESS"}]},
        )
        cache: Dict[str, Any] = {"points": np.array([[9.0, 0.0, 0.0]]), "frame_id": "old"}

        result = await _segment(bridge, ws_manager, cache, monkeypatch)

        assert "error" in result
        assert "status" not in result
        assert cache == {}


class TestTfSnapshot:
    async def test_snapshot_uses_the_canonical_tf_server(self, ws_manager, monkeypatch) -> None:
        bridge = FakeBridge(
            latched={STATUS: {"data": "NO_OBJECTS_FOUND"}, CLOUD: _cloud(1, 1.0)},
            run={STATUS: [{"data": "SEGMENTING"}, {"data": "SUCCESS"}], CLOUD: [_cloud(2, 2.0)]},
        )
        cache: Dict[str, Any] = {}
        result = await _segment(bridge, ws_manager, cache, monkeypatch)
        assert result["status"] == "SUCCESS"
        assert ws_manager.send_action_goal.call_args.kwargs["action_name"] == "/canonical_tf/tf2_buffer_server"
        assert cache["tf_rotation"] == {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}


class TestLateLatchedCloud:
    """rosbridge can replay the latched cloud only after the prompt was published."""

    async def test_previous_cloud_arriving_late_is_not_taken(self, ws_manager, monkeypatch) -> None:
        cache: Dict[str, Any] = {}
        mcp = FastMCP("test-segmentation")
        register_segmentation_tools(mcp, ws_manager, cache)

        async def segment(bridge: FakeBridge) -> Dict[str, Any]:
            monkeypatch.setattr(websocket, "create_connection", bridge.socket)
            ws_manager._ensure_connected.return_value = bridge.socket()
            async with Client(mcp) as client:
                result = await client.call_tool("segment_objects", {"prompt": "cube", "timeout": 3.0})
                raw = result.content[0].text if result.content else result.data
                return json.loads(raw) if isinstance(raw, str) else raw

        first = FakeBridge(
            latched={},
            run={STATUS: [{"data": "SEGMENTING"}, {"data": "SUCCESS"}], CLOUD: [_cloud(1, 1.0)]},
        )
        assert (await segment(first))["status"] == "SUCCESS"
        assert cache["points"][0][0] == 1.0

        # Second run: the replay of cloud 1 comes after the prompt, before the new cloud 2.
        second = FakeBridge(
            latched={},
            run={
                STATUS: [{"data": "SEGMENTING"}, {"data": "SUCCESS"}],
                CLOUD: [_cloud(1, 1.0), _cloud(2, 2.0)],
            },
        )
        assert (await segment(second))["status"] == "SUCCESS"
        assert cache["points"][0][0] == 2.0


class TestStampMemory:
    async def _two_runs(self, ws_manager, monkeypatch, first: Dict, second: Dict, cams=("arm", "arm")):
        cache: Dict[str, Any] = {}
        mcp = FastMCP("test-segmentation")
        register_segmentation_tools(mcp, ws_manager, cache)
        results = []
        for bridge_args, cam in zip((first, second), cams):
            bridge = FakeBridge(**bridge_args)
            monkeypatch.setattr(websocket, "create_connection", bridge.socket)
            ws_manager._ensure_connected.return_value = bridge.socket()
            async with Client(mcp) as client:
                result = await client.call_tool(
                    "segment_objects", {"prompt": "cube", "camera": cam, "timeout": 3.0}
                )
                raw = result.content[0].text if result.content else result.data
                results.append(json.loads(raw) if isinstance(raw, str) else raw)
        return results, cache

    async def test_arm_cloud_not_blocked_by_front_cloud_with_same_stamp(self, ws_manager, monkeypatch) -> None:
        front = {
            "latched": {},
            "run": {
                "/front/segmentation_status": [{"data": "SEGMENTING"}, {"data": "SUCCESS"}],
                "/front/segmented_pointcloud": [_cloud(5, 1.0)],
            },
        }
        arm = {"latched": {}, "run": {STATUS: [{"data": "SEGMENTING"}, {"data": "SUCCESS"}], CLOUD: [_cloud(5, 2.0)]}}
        results, cache = await self._two_runs(ws_manager, monkeypatch, front, arm, cams=("front", "arm"))
        assert results[1]["status"] == "SUCCESS"
        assert cache["points"][0][0] == 2.0

    async def test_zero_stamps_are_accepted(self, ws_manager, monkeypatch) -> None:
        run = lambda m: {"latched": {}, "run": {STATUS: [{"data": "SEGMENTING"}, {"data": "SUCCESS"}], CLOUD: [_cloud(0, m)]}}
        results, cache = await self._two_runs(ws_manager, monkeypatch, run(1.0), run(2.0))
        assert results[1]["status"] == "SUCCESS"
        assert cache["points"][0][0] == 2.0


class TestSeveralCandidates:
    """The node reports several distinct objects; the operator is asked which one is meant."""

    CANDS = [{"side": "left", "distance_m": 1.4, "score": 0.9}, {"side": "right", "distance_m": 2.1, "score": 0.8}]

    async def _run(self, ws_manager, monkeypatch, answer):
        bridge = FakeBridge(
            latched={},
            run={
                "/front" + STATUS: [{"data": "SEGMENTING"}, {"data": "MULTIPLE " + json.dumps(self.CANDS)},
                                    {"data": "SUCCESS"}],
                "/front" + CLOUD: [_cloud(2, 2.0)],
            },
        )
        sent = []
        socket = bridge.socket()
        real_send = socket.send
        socket.send = lambda raw: (sent.append(json.loads(raw)), real_send(raw))
        monkeypatch.setattr(websocket, "create_connection", bridge.socket)
        ws_manager._ensure_connected.return_value = socket
        asked = []

        async def handler(message, response_type, params, context):
            asked.append((message, params.requested_schema))
            return answer

        mcp = FastMCP("test-segmentation")
        register_segmentation_tools(mcp, ws_manager, {})
        # Handshake-era connection, as the REBOUND client (mcp 1.29, protocol 2025-11-25) opens; on a
        # 2026-07-28 connection fastmcp has no server-initiated elicitation and the tool takes the best hit.
        mode = "legacy" if answer is not None else "auto"
        async with Client(mcp, mode=mode, elicitation_handler=handler if answer is not None else None) as client:
            result = await client.call_tool("segment_objects", {"prompt": "brown box", "camera": "front", "timeout": 3.0})
        raw = result.content[0].text if result.content else result.data
        choices = [m["msg"]["data"] for m in sent if m.get("topic") == "/front/segment_choice"]
        return (json.loads(raw) if isinstance(raw, str) else raw), asked, choices

    async def test_operator_choice_is_sent_to_the_node(self, ws_manager, monkeypatch) -> None:
        result, asked, choices = await self._run(ws_manager, monkeypatch, {"value": "1"})
        (message, schema), = asked
        assert "2 × 'brown box'" in message and "front camera" in message
        titles = [o["title"] for o in schema["properties"]["value"]["oneOf"]]
        assert titles == ["left, 1.4 m away", "right, 2.1 m away"]
        assert choices == [1]
        assert result["status"] == "SUCCESS"
        assert result["choice"]["chosen"] == "right, 2.1 m away" and result["choice"]["how"] == "chosen by the operator"

    async def test_decline_takes_the_best_and_says_so(self, ws_manager, monkeypatch) -> None:
        from fastmcp.client.elicitation import ElicitResult

        result, asked, choices = await self._run(ws_manager, monkeypatch, ElicitResult(action="decline"))
        assert len(asked) == 1 and choices == [0]
        assert "did not choose (decline)" in result["choice"]["how"]
        assert "took the best hit" in result["description"]

    async def test_client_without_elicitation_takes_the_best(self, ws_manager, monkeypatch) -> None:
        result, asked, choices = await self._run(ws_manager, monkeypatch, None)
        assert asked == [] and choices == [0]
        assert result["status"] == "SUCCESS" and "took the best hit" in result["choice"]["how"]


class TestRememberedChoice:
    """While approaching, the robot segments again and again: the operator's choice is reused, not asked again."""

    LEFT = {"side": "left", "distance_m": 1.4, "score": 0.9, "xyz": [-0.5, 0.0, 1.4], "frame": "front_optical"}
    RIGHT = {"side": "right", "distance_m": 2.1, "score": 0.8, "xyz": [0.6, 0.0, 2.1], "frame": "front_optical"}

    async def _segment(self, client, monkeypatch, ws_manager, cands):
        bridge = FakeBridge(
            latched={},
            run={
                "/front" + STATUS: [{"data": "SEGMENTING"}, {"data": "MULTIPLE " + json.dumps(cands)}, {"data": "SUCCESS"}],
                "/front" + CLOUD: [_cloud(len(cands) * 10 + int(cands[0]["xyz"][0] * 10), 2.0)],
            },
        )
        sent = []
        socket = bridge.socket()
        real_send = socket.send
        socket.send = lambda raw: (sent.append(json.loads(raw)), real_send(raw))
        monkeypatch.setattr(websocket, "create_connection", bridge.socket)
        ws_manager._ensure_connected.return_value = socket
        result = await client.call_tool("segment_objects", {"prompt": "brown box", "camera": "front", "timeout": 3.0})
        raw = result.content[0].text if result.content else result.data
        return (json.loads(raw) if isinstance(raw, str) else raw), [
            m["msg"]["data"] for m in sent if m.get("topic") == "/front/segment_choice"]

    async def _session(self, ws_manager, answers):
        asked = []

        async def handler(message, response_type, params, context):
            asked.append(message)
            return answers.pop(0)

        mcp = FastMCP("test-segmentation")
        register_segmentation_tools(mcp, ws_manager, {})
        return Client(mcp, mode="legacy", elicitation_handler=handler), asked

    async def test_second_segmentation_takes_the_same_object_without_asking(self, ws_manager, monkeypatch) -> None:
        client, asked = await self._session(ws_manager, [{"value": "1"}])
        async with client:
            first, c1 = await self._segment(client, monkeypatch, ws_manager, [self.LEFT, self.RIGHT])
            # Robot moved: the same two boxes, now in the other order and a little shifted
            right2 = {**self.RIGHT, "xyz": [0.55, 0.0, 1.9], "score": 0.95}
            second, c2 = await self._segment(client, monkeypatch, ws_manager, [right2, self.LEFT])
        assert len(asked) == 1 and c1 == [1] and c2 == [0]
        assert first["choice"]["how"] == "chosen by the operator"
        assert "not asked again" in second["choice"]["how"]

    async def test_other_object_far_from_the_choice_is_asked_again(self, ws_manager, monkeypatch) -> None:
        client, asked = await self._session(ws_manager, [{"value": "1"}, {"value": "0"}])
        async with client:
            await self._segment(client, monkeypatch, ws_manager, [self.LEFT, self.RIGHT])
            far = [{**self.LEFT, "xyz": [-2.0, 0.0, 3.0]}, {**self.RIGHT, "xyz": [2.0, 0.0, 3.5]}]
            second, _ = await self._segment(client, monkeypatch, ws_manager, far)
        assert len(asked) == 2 and second["choice"]["how"] == "chosen by the operator"

    async def test_two_candidates_near_the_choice_are_asked_again(self, ws_manager, monkeypatch) -> None:
        client, asked = await self._session(ws_manager, [{"value": "1"}, {"value": "0"}])
        async with client:
            await self._segment(client, monkeypatch, ws_manager, [self.LEFT, self.RIGHT])
            both_near = [{**self.RIGHT, "xyz": [0.45, 0.0, 2.1]}, {**self.RIGHT, "xyz": [0.75, 0.0, 2.1]}]
            await self._segment(client, monkeypatch, ws_manager, both_near)
        assert len(asked) == 2
