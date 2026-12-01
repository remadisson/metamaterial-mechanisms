# Native simulation backend (no Rhino / Grasshopper / Karamba3D)

This is a drop-in replacement for the original Windows-only simulation
pipeline (`Rhino 5 + Grasshopper + Karamba3D + two custom .gha components`).
It re-implements the linear-static structural analysis as a small Python
**3D frame FEM solver** and serves it over the exact same WebSocket protocol,
so the existing JavaScript editor runs unchanged.

## Why

On macOS (Apple Silicon, Rhino 9) the original pipeline cannot run:

1. **Karamba3D 2.2.0 ships `libkaramba.dylib` as x86_64 only.** A native
   arm64 Rhino process cannot load an x86_64 plugin, and the Rhino 9 Mac
   build is arm64 (no Rosetta path for a native process).
2. **The custom `MetamaterialSimulation{Input,Output}.gha` components are
   Windows PE32 / .NET Framework 4.5 binaries** targeting Rhino 5 /
   Grasshopper 0.9, and they depend on WinForms/WPF
   (`System.Windows.Forms`, `PresentationCore`, `RhinoApp.MainApplicationWindow`),
   none of which exist in Rhino 9 on macOS.
3. `websocket-sharp` and the .gh definition are equally Windows-era artifacts.

The editor itself is pure JavaScript and needs no changes.

## How to run

```bash
# from this directory
./start_native.sh              # first run auto-creates .venv and installs deps
```

or manually:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python server.py     # defaults to ws://127.0.0.1:1234/simulation
```

Then start the editor (`npm start` in `editor/`) and make sure the simulation
URL field reads `127.0.0.1:1234`.

## Protocol (unchanged from the original)

```
editor -> server   {"method": "SetMesh",         "parameters": {"vertices": [x,y,z,...], "edges": [i,j,...], "stiffness": [s,...]}}
editor -> server   {"method": "SetAnchorPoints", "parameters": {"anchorPoints": [x,y,z,...]}}
editor -> server   {"method": "Simulate",        "parameters": {"forceVector": [fx,fy,fz], "loadVertex": [x,y,z]}}
server -> editor   {"Method": "GetTransformedVertices", "Parameters": {"Vertices": [x,y,z,...]}}
```

## Physics model

* Every mesh edge becomes a **3D Euler-Bernoulli beam element** (2 nodes ×
  6 DOF = 12 DOF: `ux uy uz rx ry rz`), the same element family Karamba3D uses.
* Circular cross-section (isotropic bending, so member orientation is
  irrelevant) with radius scaled by the per-edge `stiffness` value the editor
  already sends — thin flexible "hinges" at low stiffness, thick members at
  high stiffness. (The original `.gh` *discarded* this value; here it is used.)
* Anchors become fully fixed supports; the load vertex receives the force
  vector on its translational DOF. Linear-static solve `K u = f` via sparse
  Cholesky.

### Tuning

The absolute Young's modulus only scales the *magnitude* of deformation, not
its shape. Edit the constants at the top of `solver.py`:

* `E_MODULUS` — higher ⇒ smaller deflections.
* `RADIUS_HINGE` / `RADIUS_MEMBER` — cross-section radius at stiffness 0 and 1.

## Tests

```bash
.venv/bin/python test_solver.py      # axial / bending / rotation vs closed-form
.venv/bin/python test_protocol.py    # end-to-end WebSocket round-trip
```

## Differences vs. the original Karamba3D pipeline

* Results are physically correct but not bit-identical to Karamba3D (the
  original also dropped per-edge stiffness, so it analysed a uniform beam
  network; this solver uses the stiffness the editor sends).
* No license, no Rhino, runs natively on Apple Silicon.
