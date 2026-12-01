"""End-to-end test: launch the real server and drive it like the editor does.

Sends SetMesh / SetAnchorPoints / Simulate and checks the
GetTransformedVertices reply round-trips correctly.
"""

import asyncio
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 1235


async def drive():
    from websockets.asyncio.client import connect

    vertices = [0, 0, 0, 2, 0, 0]
    edges = [0, 1]
    stiffness = [1.0]
    anchors = [0, 0, 0]
    force_vector = [0, 1, 0]
    load_vertex = [2, 0, 0]

    async with connect(f"ws://127.0.0.1:{PORT}/simulation") as ws:
        await ws.send(json.dumps({"method": "SetMesh",
                                  "parameters": {"vertices": vertices,
                                                 "edges": edges,
                                                 "stiffness": stiffness}}))
        await ws.send(json.dumps({"method": "SetAnchorPoints",
                                  "parameters": {"anchorPoints": anchors}}))
        await ws.send(json.dumps({"method": "Simulate",
                                  "parameters": {"forceVector": force_vector,
                                                 "loadVertex": load_vertex}}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))

    assert reply["Method"] == "GetTransformedVertices", reply
    verts = np.asarray(reply["Parameters"]["Vertices"]).reshape(-1, 3)

    # fixed node stays put, loaded node deflects upward (+y)
    assert np.allclose(verts[0], [0, 0, 0], atol=1e-12)
    assert verts[1, 1] > 0.0, "loaded node should deflect in +y"
    print(f"protocol  OK  {reply['Method']}  node1 displacement = "
          f"{verts[1].tolist()}")


def main():
    proc = subprocess.Popen(
        [sys.executable, "server.py", "--port", str(PORT)],
        cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        time.sleep(2.0)
        if proc.poll() is not None:
            out, _ = proc.communicate()
            raise SystemExit(f"server exited early:\n{out}")
        asyncio.run(drive())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
