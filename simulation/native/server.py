"""WebSocket bridge: drop-in replacement for the Rhino/Grasshopper/Karamba
simulation backend.

Speaks the exact protocol the metamaterial-mechanisms editor expects:

    editor -> server   {"method": "SetMesh",         "parameters": {"vertices": [...], "edges": [...], "stiffness": [...]}}
    editor -> server   {"method": "SetAnchorPoints", "parameters": {"anchorPoints": [x,y,z,...]}}
    editor -> server   {"method": "Simulate",        "parameters": {"forceVector": [fx,fy,fz], "loadVertex": [x,y,z]}}
    server -> editor   {"Method": "GetTransformedVertices", "Parameters": {"Vertices": [x,y,z,...]}}

Usage:
    python server.py [--port 1234] [--host 127.0.0.1]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from solver import FrameSolver

DEFAULT_PORT = 1234
DEFAULT_HOST = "127.0.0.1"


def _flattened_to_points(values):
    arr = np.asarray(values, dtype=float)
    if arr.size % 3 != 0:
        raise ValueError("vertex array length is not a multiple of 3")
    return arr.reshape(-1, 3)


def _nearest_index(points, target):
    """Index of the vertex closest to ``target`` (snaps exact/near matches)."""
    target = np.asarray(target, dtype=float)
    d = np.sum((points - target) ** 2, axis=1)
    return int(np.argmin(d))


class SimulationState:
    def __init__(self):
        self.solver = FrameSolver()
        self.vertices = None      # (N, 3)
        self.edges = None         # (M, 2) int
        self.stiffness = None     # (M,) or None
        self.anchor_points = None  # (K, 3)
        self.force = None         # (3,)
        self.load_vertex = None   # (3,)

    def set_mesh(self, params):
        vertices = _flattened_to_points(params["vertices"])
        edges_raw = np.asarray(params.get("edges", []), dtype=int)
        if edges_raw.size % 2 != 0:
            raise ValueError("edge array length is not a multiple of 2")
        edges = edges_raw.reshape(-1, 2)
        stiffness = params.get("stiffness")
        if stiffness is not None:
            stiffness = np.asarray(stiffness, dtype=float)
        self.vertices = vertices
        self.edges = edges
        self.stiffness = stiffness

    def set_anchors(self, params):
        self.anchor_points = _flattened_to_points(params["anchorPoints"])

    def simulate(self, params):
        self.force = np.asarray(params["forceVector"], dtype=float)
        self.load_vertex = np.asarray(params["loadVertex"], dtype=float)

        if self.vertices is None or self.edges is None:
            return None

        anchors = []
        if self.anchor_points is not None and self.anchor_points.size:
            for ap in self.anchor_points:
                anchors.append(_nearest_index(self.vertices, ap))

        load_index = _nearest_index(self.vertices, self.load_vertex)

        deformed = self.solver.solve(
            self.vertices, self.edges, self.stiffness,
            anchors, load_index, self.force,
        )
        return deformed

    def transformed_vertices(self, deformed):
        return {"Method": "GetTransformedVertices",
                "Parameters": {"Vertices": deformed.reshape(-1).tolist()}}


def load_port(paths):
    for p in paths:
        if p and os.path.exists(p):
            try:
                with open(p) as fh:
                    cfg = json.load(fh)
                return int(cfg["simulation"]["port"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return DEFAULT_PORT


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))

    parser = argparse.ArgumentParser(description="Native metamaterial simulation")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=None,
                        help=f"WebSocket port (default: from config.json or {DEFAULT_PORT})")
    args = parser.parse_args()

    port = args.port or load_port([os.path.join(repo_root, "config.json"),
                                   os.path.join(here, "config.json")])

    import asyncio
    try:
        from websockets.asyncio.server import serve
    except ImportError:  # older websockets
        from websockets import serve

    state = SimulationState()

    async def handler(websocket):
        peer = websocket.remote_address
        print(f"[simulation] editor connected: {peer}")
        async for raw in websocket:
            try:
                msg = json.loads(raw)
            except (ValueError, TypeError):
                print("[simulation] ignoring non-JSON message")
                continue

            method = msg.get("method")
            params = msg.get("parameters") or {}
            try:
                if method == "SetMesh":
                    state.set_mesh(params)
                    print(f"[simulation] SetMesh: {state.vertices.shape[0]} vertices, "
                          f"{state.edges.shape[0]} edges")
                elif method == "SetAnchorPoints":
                    state.set_anchors(params)
                    print(f"[simulation] SetAnchorPoints: "
                          f"{state.anchor_points.shape[0]} anchors")
                elif method == "Simulate":
                    deformed = state.simulate(params)
                    if deformed is not None:
                        reply = state.transformed_vertices(deformed)
                        await websocket.send(json.dumps(reply))
                        print(f"[simulation] Simulate -> sent "
                              f"{deformed.shape[0]} vertices")
                    else:
                        print("[simulation] Simulate: no mesh yet, skipping")
                else:
                    print(f"[simulation] unknown method: {method!r}")
            except Exception as exc:  # keep serving on bad input
                print(f"[simulation] error handling {method!r}: {exc}")

    async def run():
        async with serve(handler, args.host, port):
            print(f"[simulation] listening on ws://{args.host}:{port}/simulation")
            await asyncio.Future()  # run forever

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
