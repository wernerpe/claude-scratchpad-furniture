# Station scene -- provenance

Vendored 2026-08-28 from Peter's station repo: the furniture around the arm
downstairs -- the table both arms bolt to, the shelf beside it, and the
second (parked) arm. "Load in the table asset and the shelf from the other
repo like we had it before; it reflects the actual setup downstairs."

    franka_manipulation_station/assets/table/franka_table.urdf
    franka_manipulation_station/assets/table/franka_table_decimated.obj
    franka_manipulation_station/assets/table/franka_table_decimated.mtl
    franka_manipulation_station/assets/shelves/simple_shelf.urdf

Checksums (md5, byte-identical to the source -- nothing in these four files
was edited; the table URDF references its mesh by a relative filename, which
drake resolves against the URDF's own directory, so no package rewrite was
needed):

    ab8e70b90d2302cc75432c5066307b12  franka_table.urdf
    b1393a3c25c879607671e5421ef0c214  franka_table_decimated.obj
    41e7d22d695ee28ac29a8a5282516a2b  franka_table_decimated.mtl
    f4f73e5fe5d343a86f757555130ea089  simple_shelf.urdf

## Where the poses in `add_station_scene.yaml` come from

The base poses are the hardware scenario the FinRay gripper was vendored
against -- `scenarios/dual_arm_hardware_taskspace.yaml` (md5
`89d8434d7532170fa3f18187124337bf`), the file that records the real base
spacing on the bench:

* world frame = this arm's `panda_link0`, identical to this repo's own
  convention (`add_franka_control.yaml` welds the arm at the world origin);
* `table_origin`: translation `[0.35, 0.2, -0.693]`, `Rz(180 deg)` -- the
  table's collision box top lands 8 mm below the arm's base plane;
* `panda2_origin` (the second arm): translation `[1.10, 0.0, 0.0]`,
  `Rz(180 deg)` -- facing this arm across the table;
* park pose `[1.571, -0.785, 0, -2.356, 0, 1.571, 0.785]` -- the scenario's
  `default_joint_positions` for `panda2`; its FinRay hand (a second instance
  of `models/finray/finray_hand_frozen.urdf`) welds to `panda_link8` at
  `Rz(-45 deg)`, same mount as ours.

The hardware scenario dropped the shelf (not used for pallet unloading), so
the shelf pose is from its parent scenario `dual_arm_shelf_hand_frozen.yaml`
(md5 `4cf717ab9d9fd768a3f7732e73c22ca7`), the dual-arm shelf setup that
stood downstairs before:

* `shelf_origin`: translation `[0.35, -0.72, -0.76]`, identity rotation.

That parent scenario places the table at x = 0.29; the hardware scenario
moved it to x = 0.35 when panda2 went to 1.10 m, and the hardware file wins.

## `panda_arm_parked.urdf` -- generated, not copied

The parked second arm is a **fixed-joint bake** of the same Panda model this
repo already uses (`package://drake_models/franka_description/urdf/
panda_arm.urdf`, source md5 `3eeec20dc43b67cbe743f25f2b22a692` from the
pinned drake_models), so its meshes stay drake's and nothing new is
vendored for it. Rule: every revolute joint (all have axis `0 0 1`) becomes
a fixed joint whose origin is the original origin composed with
`Rz(q_park)`; links, inertials, visuals and the 58 collision spheres are
preserved verbatim; joint limit/dynamics/safety tags and transmissions are
dropped. Verified by FK against the articulated model at the park pose:
worst link frame error over `panda_link1..8` is 4.2e-16 m / 1.2e-15 rad.

The station repo's own `assets/franka_description/urdf/panda_arm.urdf` was
NOT used as the base: it duplicates the same Franka description with
station-local mesh paths, which would have meant vendoring another mesh set
for no geometric difference.

## Deliberately not taken

* `base_plate1/2` (4 mm mounting plates under each arm) and `camera_cage`
  -- rig hardware around the cell, not something any planned motion can
  reach before the table/shelf/arm bodies themselves do. Interim stand-in
  (2026-09-04, Peter: "virtual walls that cover the footprint of the table
  so the robots don't reach beyond that"): `station_fence.urdf` +
  `models/add_station_fence.yaml`, 0.02 m welded walls on the slab's edges
  wrapped behind the shelf, generated here (not vendored), every
  coordinate derived in that yaml's header from the two vendored URDFs and
  their poses above. Included from `models/add_station_furniture.yaml`, so
  it is in every plant that has the furniture. When the real cage geometry
  is vendored it replaces the walls; the scene group name `fence` and the
  0.05 m bar stay. (`station_fence_ceiling.urdf` is an optional lid,
  included by nothing.)
* The second arm is **static scenery** here: a parked visual + collision
  body set with zero DoF. If the second arm ever moves in this repo, that
  is a second driver, not a bigger scene file.

## Who loads this

`models/add_station_scene.yaml` (furniture via
`models/add_station_furniture.yaml` + the parked bake) is included by
`models/add_franka_control_with_scene.yaml`, the default model of the
fcisim plant and the GUI viewer. The driver's own controller model
(`--mbp_model_runpath`, `models/add_franka_control.yaml`) stays arm +
gripper only -- inverse dynamics must not see furniture; the split is
asserted by `sil/fcisim/fcisim_plant_test.cc`.

The runtime scene check (`tools/scene_check.py`, preflight section 6b;
phase 2b, 2026-09-15, replaced it with `planning_utils/certify.py` and moved
the plant to `planning_utils/fr3/station_plant.py`)
loads `models/add_franka_control_with_scene_arm2.yaml` instead: the same
furniture file plus the ordinary articulated Panda at the same base pose
(`models/add_station_arm2_articulated.yaml`), so the second arm's joints
can be set to a MEASURED configuration. That plant is for kinematic
distance queries only -- nothing that simulates or controls ever loads it.
`tools/test_scene_check.py` pins it to this parked bake at the park pose
to machine precision, so the two copies of the base pose cannot drift
apart silently. (The "second arm is static scenery" note above still
holds for the simulator; a check-time articulated model is not a driver.)
