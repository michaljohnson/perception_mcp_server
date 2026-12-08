"""SAM3 segmentation tool wrapper.

Triggers a SAM3-style segmentation ROS node (GroundingDINO + SAM) by
publishing a text prompt to /segment_text (arm camera) or
/front/segment_text (front camera) and waiting for a status reply on
/segmentation_status. The node also publishes /segmentation_mask and
/segmented_pointcloud (prefixed for the front camera).

The segmented point cloud is cached in memory so that
get_topdown_grasp_pose / get_topdown_placing_pose can read it without
re-subscribing (avoids QoS / timing issues with rosbridge).

Requires: a segmentation ROS node running for each camera you want to
query (arm + front, if both).

Several distinct objects for one prompt: the node answers "MULTIPLE <json>"
and waits for an index on /segment_choice. This tool asks the operator
through MCP elicitation which one is meant; without an answer it takes the
best hit and says so in its result. ctx.elicit needs a handshake-era MCP
connection (protocol <= 2025-11-25, as the REBOUND client opens); on a
2026-07-28 connection asking fails and the best hit is taken.
"""

import asyncio
import json
import time
import threading
import uuid

import websocket
from fastmcp import Context, FastMCP

import numpy as np

from perception_mcp.utils.transforms import _tf_lookup, _transform_points
from perception_mcp.utils.websocket import WebSocketManager


def register_segmentation_tools(
    mcp: FastMCP,
    ws_manager: WebSocketManager,
    segmentation_cache: dict,
) -> None:
    """Register LangSAM segmentation tools (via ROS node)."""
    # Stamp of the last cloud this server accepted, per cloud topic
    last_cloud_stamp: dict = {}
    # Longest wait for the operator's choice; the cloud listener waits this much longer too
    ask_budget_s = 180.0
    # The operator's last choice per prompt, as a point in odom: later segmentations take the candidate
    # nearest to it instead of asking again (the robot keeps segmenting while it approaches).
    chosen: dict = {}
    remember_s, same_object_m = 600.0, 0.4

    def _in_odom(cands: list) -> list:
        """Each candidate's centre in odom, or None (no 3D point from the node, or no TF)."""
        out = []
        for c in cands:
            try:
                t, r = _tf_lookup(ws_manager, c["frame"], "odom", timeout=3.0)
                out.append(_transform_points(np.array([c["xyz"]], dtype=float), t, r)[0])
            except Exception:
                out.append(None)
        return out

    def _remembered(prompt: str, points: list):
        """(index, distance) of the candidate at the operator's earlier choice, or None."""
        last = chosen.get(prompt.strip().lower())
        if last is None or time.time() - last["t"] > remember_s:
            return None
        near = sorted((float(np.linalg.norm(p - last["odom"])), i) for i, p in enumerate(points) if p is not None)
        near = [x for x in near if x[0] <= same_object_m]
        if len(near) != 1:  # none near it, or two: ask rather than guess
            return None
        d, i = near[0]
        return i, d

    def _label(c: dict) -> str:
        return f"{c['side']}, {c['distance_m']} m away" if c.get("distance_m") is not None else c["side"]

    async def _ask(ctx: Context, prompt: str, camera: str, cands: list) -> tuple:
        """(index, how): the operator's choice, else 0 (the best hit)."""
        options = {str(i): {"title": _label(c)} for i, c in enumerate(cands)}
        try:
            r = await ctx.elicit(
                f"The {camera} camera sees {len(cands)} × '{prompt}'. Which one do you mean?",
                response_type=options,
            )
        except Exception as e:  # client without elicitation
            return 0, f"could not ask ({type(e).__name__}): took the best hit"
        if r.action == "accept" and str(r.data) in options:
            return int(r.data), "chosen by the operator"
        return 0, f"operator did not choose ({r.action}): took the best hit"

    @mcp.tool(
        description=(
            "Segment objects using SAM3 (remote GroundingDINO + SAM).\n\n"
            "Sends a text prompt to a segmentation_node_remote ROS instance\n"
            "and produces a pixel-precise mask plus a segmented point cloud.\n"
            "Two cameras are supported:\n"
            "  camera='arm'   (default) — arm_camera, use for grasping\n"
            "  camera='front' — front_rgbd_camera, use for approach/nav\n\n"
            "The arm camera can only see objects when the arm is lowered into\n"
            "a look-down pose; the front camera sees the scene from far away\n"
            "and is the right choice for the navigator to refine its approach\n"
            "pose while the arm stays in 'look_forward'.\n\n"
            "PREREQUISITE: both segmentation nodes must be running; they are\n"
            "started automatically by start_ros_stack.sh.\n\n"
            "The segmented point cloud is cached so that\n"
            "get_topdown_grasp_pose() can access it immediately; the cached\n"
            "frame_id is the camera's optical frame and is transformed to\n"
            "base_footprint via TF inside get_topdown_grasp_pose.\n\n"
            "Example usage:\n"
            "- segment_objects(prompt='red ball', camera='front')\n"
            "- segment_objects(prompt='scissors', camera='arm')\n"
            "- segment_objects(prompt='bottle')  # defaults to arm\n"
        ),
    )
    async def segment_objects(
        ctx: Context,
        prompt: str,
        camera: str = "arm",
        timeout: float = 30.0,
    ) -> dict:
        """Segment objects by sending a text prompt to a SAM3 ROS node.

        Args:
            prompt: Text description of objects to find (e.g. 'scissors', 'cube').
            camera: Which segmentation node to trigger — 'arm' (default) for
                    grasping, 'front' for far-away detection during navigation.
            timeout: Max seconds to wait for segmentation result (default 30s,
                     first call may take longer due to model loading).

        Returns:
            dict with segmentation status and cached point cloud info.
        """
        loop = asyncio.get_running_loop()

        def ask(cands: list) -> tuple:
            return asyncio.run_coroutine_threadsafe(_ask(ctx, prompt, camera, cands), loop).result()

        return await asyncio.to_thread(_segment, prompt, camera, timeout, ask)

    def _segment(prompt: str, camera: str, timeout: float, ask) -> dict:
        # A failed run must not leave the previous result for the grasp and
        # place tools.
        segmentation_cache.clear()

        camera = (camera or "arm").lower()
        if camera == "arm":
            topic_prefix = ""
        elif camera == "front":
            topic_prefix = "/front"
        else:
            return {
                "error": (
                    f"Unknown camera '{camera}'. Use 'arm' (default) or 'front'."
                )
            }

        text_topic = f"{topic_prefix}/segment_text"
        status_topic = f"{topic_prefix}/segmentation_status"
        pointcloud_topic = f"{topic_prefix}/segmented_pointcloud"
        mask_topic = f"{topic_prefix}/segmentation_mask"
        choice_topic = f"{topic_prefix}/segment_choice"
        choice: dict = {}
        # Start listening for the pointcloud BEFORE triggering segmentation,
        # using a dedicated websocket connection to avoid conflicts with the
        # main ws_manager connection (which will be used for status polling).
        #
        # IMPORTANT: /segmented_pointcloud is TRANSIENT_LOCAL (latched), so
        # any new subscriber immediately receives the LAST published cloud
        # from the PREVIOUS segmentation. We must filter that out:
        #   1. Phase 1 (200ms window): collect any latched message and remember
        #      its header stamp as `stale_stamp`.
        #   2. Phase 2: wait for a message whose stamp DIFFERS from
        #      `stale_stamp` (= the freshly produced pointcloud from this
        #      segmentation run).
        # If there's no latched message (first ever call), `stale_stamp` is
        # None and Phase 2 accepts the first message it sees.
        # Without this fix, post-creep segmentations returned the pre-creep
        # pointcloud, making get_topdown_grasp_pose return a stale centroid
        # — root cause of the cube-pick failure on 2026-05-04.
        pc_result = {"data": None, "error": None}
        ready_event = threading.Event()
        cancelled = threading.Event()

        def _capture_pointcloud():
            try:
                import websocket as _ws

                pc_ws = _ws.create_connection(ws_manager.url, timeout=timeout)
                sub_id = f"pc_capture:{uuid.uuid4().hex[:8]}"
                pc_ws.send(json.dumps({
                    "op": "subscribe",
                    "id": sub_id,
                    "topic": pointcloud_topic,
                    "type": "sensor_msgs/msg/PointCloud2",
                }))

                # Phase 1 — wait up to 1.5 s for the latched (stale) replay;
                # DDS discovery of a new subscription often takes longer than
                # a few hundred ms. After the first message, drain for 250 ms.
                stale_stamp = None
                pc_ws.settimeout(1.5)
                try:
                    while True:
                        raw = pc_ws.recv()
                        data = json.loads(raw)
                        if data.get("topic") != pointcloud_topic:
                            continue
                        msg = data.get("msg", {})
                        stamp = msg.get("header", {}).get("stamp", {})
                        stale_stamp = (
                            stamp.get("sec", 0),
                            stamp.get("nanosec", 0),
                        )
                        pc_ws.settimeout(0.25)
                except (_ws.WebSocketTimeoutException, OSError, TimeoutError):
                    pass  # no more latched messages

                # Signal main thread it can publish the prompt now.
                ready_event.set()

                # Phase 2 — wait for the fresh pointcloud (stamp != stale);
                # with several candidates it comes only after the choice.
                pc_ws.settimeout(timeout + ask_budget_s)
                while True:
                    raw = pc_ws.recv()
                    data = json.loads(raw)
                    if data.get("topic") != pointcloud_topic:
                        continue
                    msg = data.get("msg", {})
                    stamp = msg.get("header", {}).get("stamp", {})
                    msg_stamp = (
                        stamp.get("sec", 0),
                        stamp.get("nanosec", 0),
                    )
                    # A zero stamp says nothing about freshness.
                    if msg_stamp != (0, 0) and msg_stamp in (
                        stale_stamp, last_cloud_stamp.get(pointcloud_topic)
                    ):
                        continue  # a replay of an earlier cloud; keep waiting
                    if cancelled.is_set():
                        break
                    points, colors, frame_id = ws_manager._parse_pointcloud(msg)
                    pc_result["data"] = (points, colors, frame_id)
                    last_cloud_stamp[pointcloud_topic] = msg_stamp
                    break

                pc_ws.send(json.dumps({
                    "op": "unsubscribe",
                    "id": sub_id,
                    "topic": pointcloud_topic,
                }))
                pc_ws.close()
            except Exception as e:
                pc_result["error"] = str(e)
                ready_event.set()  # don't block main thread on error

        pc_thread = threading.Thread(target=_capture_pointcloud, daemon=True)
        pc_thread.start()

        # /segmentation_status is latched as well: a new subscriber first gets
        # the previous run's status. Listen on an own connection opened before
        # the prompt, drop that replay, and take SUCCESS / NO_OBJECTS_FOUND only
        # after this run's SEGMENTING (except 'ERROR: No image', which the node
        # sends before it).
        try:
            status_ws = websocket.create_connection(ws_manager.url, timeout=timeout)
            status_ws.send(json.dumps({
                "op": "subscribe",
                "id": f"status:{uuid.uuid4().hex[:8]}",
                "topic": status_topic,
                "type": "std_msgs/msg/String",
            }))
            status_ws.settimeout(0.25)
            try:
                while True:
                    status_ws.recv()
            except (websocket.WebSocketTimeoutException, OSError, TimeoutError):
                pass
        except Exception as e:
            return {"error": f"Failed to subscribe to {status_topic}: {str(e)}"}

        try:
            # Wait for capture thread to finish draining latched messages before
            # publishing the prompt. Without this, the prompt could trigger SAM3
            # to publish a new pointcloud BEFORE the capture thread has subscribed
            # and recorded the stale baseline.
            if not ready_event.wait(timeout=5.0):
                cancelled.set()
                return {
                    "error": (
                        f"Subscription to {pointcloud_topic} not ready; nothing was "
                        "segmented. Try again."
                    )
                }

            # Publish the text prompt to the selected camera's /segment_text
            try:
                ws = ws_manager._ensure_connected()
                pub_msg = {
                    "op": "publish",
                    "topic": text_topic,
                    "type": "std_msgs/msg/String",
                    "msg": {"data": prompt},
                }
                ws.send(json.dumps(pub_msg))
            except Exception as e:
                return {"error": f"Failed to publish prompt: {str(e)}"}

            def next_status(seen_segmenting: bool, skip: str = "") -> str:
                deadline = time.monotonic() + timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out waiting for segmentation result")
                    status_ws.settimeout(remaining)
                    data = json.loads(status_ws.recv())
                    if data.get("topic") != status_topic:
                        continue
                    value = data.get("msg", {}).get("data", "UNKNOWN")
                    if value == "SEGMENTING":
                        seen_segmenting = True
                    elif (seen_segmenting or value == "ERROR: No image") and not (skip and value.startswith(skip)):
                        return value

            try:
                status = next_status(False)
                if status.startswith("MULTIPLE "):
                    cands = json.loads(status.split(" ", 1)[1])
                    points = _in_odom(cands)
                    again = _remembered(prompt, points)
                    if again:
                        index, how = again[0], f"same object as the operator's earlier choice ({again[1]:.2f} m from it), not asked again"
                    else:
                        index, how = ask(cands)
                    if points[index] is not None and (again or how == "chosen by the operator"):
                        chosen[prompt.strip().lower()] = {"odom": points[index], "t": time.time()}
                    choice = {"candidates": [_label(c) for c in cands], "chosen": _label(cands[index]), "how": how}
                    ws_manager._ensure_connected().send(json.dumps({
                        "op": "publish", "topic": choice_topic, "type": "std_msgs/msg/Int32", "msg": {"data": index},
                    }))
                    status = next_status(True, skip="MULTIPLE")
            except (TimeoutError, websocket.WebSocketTimeoutException):
                return {
                    "error": (
                        f"Timeout ({timeout}s) waiting for segmentation result on "
                        f"{status_topic}. Is the {camera}-camera segmentation node "
                        f"running? Check start_ros_stack.sh logs."
                    )
                }
            except Exception as e:
                return {"error": f"Failed to get status: {str(e)}"}
        finally:
            status_ws.close()

        if status == "SUCCESS":
            # Wait for the pointcloud capture thread to finish
            pc_thread.join(timeout=10.0)

            if pc_result["data"] is None:
                return {
                    "error": (
                        f"Segmentation of '{prompt}' on {camera} camera reported "
                        f"SUCCESS, but its point cloud did not arrive"
                        + (f" ({pc_result['error']})" if pc_result["error"] else "")
                        + ". Nothing is cached; segment again."
                    )
                }
            points, colors, frame_id = pc_result["data"]
            segmentation_cache["points"] = points
            segmentation_cache["colors"] = colors
            segmentation_cache["frame_id"] = frame_id
            segmentation_cache["prompt"] = prompt
            segmentation_cache["camera"] = camera
            segmentation_cache["timestamp"] = time.time()
            # Snapshot the camera→base_footprint TF at segmentation
            # time and cache it. This ensures that a later
            # get_topdown_grasp_pose call produces a correct base-frame
            # centroid even if the base or arm moved in between: the
            # pointcloud points were captured relative to the camera pose
            # at THIS instant, and must be transformed with the TF at
            # THIS instant (not a fresh lookup at call time).
            segmentation_cache.pop("tf_translation", None)
            segmentation_cache.pop("tf_rotation", None)
            try:
                translation, rotation = _tf_lookup(ws_manager, frame_id, "base_footprint", timeout=3.0)
                segmentation_cache["tf_translation"] = translation
                segmentation_cache["tf_rotation"] = rotation
            except Exception:
                pass  # grasping tool will fall back to a fresh lookup
            pc_info = f" Point cloud cached ({len(points)} points)."

            out = {
                "status": "SUCCESS",
                "prompt": prompt,
                "camera": camera,
                "outputs": {
                    "mask_topic": mask_topic,
                    "pointcloud_topic": pointcloud_topic,
                },
                "description": (
                    f"Segmentation of '{prompt}' on {camera} camera completed."
                    f"{pc_info}"
                ),
            }
            if choice:
                out["choice"] = choice
                out["description"] += (
                    f" {len(choice['candidates'])} matching objects ({'; '.join(choice['candidates'])}):"
                    f" segmented the {choice['chosen']} one, {choice['how']}."
                )
            return out
        elif status == "NO_OBJECTS_FOUND":
            return {
                "status": "NO_OBJECTS_FOUND",
                "prompt": prompt,
                "camera": camera,
                "description": (
                    f"No objects matching '{prompt}' were found in the "
                    f"{camera} camera view."
                ),
            }
        else:
            return {
                "status": status,
                "prompt": prompt,
                "camera": camera,
                "description": f"Segmentation returned status: {status}",
            }
