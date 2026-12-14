# FinRay gripper model -- provenance

Vendored 2026-08-28 from Peter's station repo (the model the dual-arm
hardware experiments load):

    franka_manipulation_station/assets/franka_description/urdf/hand_finray_frozen_open.urdf
    franka_manipulation_station/assets/tri_finray_gripper/meshes/franka_finger_holder_left_normals.obj
    franka_manipulation_station/assets/tri_finray_gripper/meshes/franka_finger_holder_right_normals.obj
    franka_manipulation_station/assets/tri_finray_gripper/meshes/soft_gripper_finger_normals.obj

Why this variant: it is the one the hardware stack actually loads -- both the
hardware scenario `scenarios/dual_arm_hardware_taskspace.yaml` and the LCM
hardware interface `hardware_interface/panda_lcm_interface.py` parse exactly
this URDF and weld it to `panda_link8` with `Rpy(0, 0, -45 deg)`, translation
zero. Sibling variants not taken: `hand_finray.urdf` (actuated prismatic
fingers + hydroelastic contact, for grasp sim), `hand_finray_frozen_open_spheres.urdf`
(sphere collision proxies for a GPU collision checker).

Mesh checksums (md5, byte-identical to the source):

    a629972b16d075e5abb80d03cc4f1063  franka_finger_holder_left_normals.obj
    7be5d9240b09e784f5421be460a280ef  franka_finger_holder_right_normals.obj
    a154b8cfb811368198b97b54170e01b6  soft_gripper_finger_normals.obj

## What was changed

`finray_hand_frozen.urdf` is the source URDF with only reference edits:

* robot name `hand` -> `finray_hand`.
* hand-body visual `package://assets/franka_description/meshes/visual/hand.gltf`
  -> `package://drake_models/...` (same Franka hand mesh, drake's copy; not
  re-vendored).
* finger meshes `package://tri_finray_gripper/meshes/...`
  -> `package://driver_models/finray/meshes/...` (this directory).
* commented-out stock-finger visuals and dead ros transmissions dropped.

Inertials, collision geometry (4 spheres on the hand, one box per finger),
finger weld poses (frozen fully open at y = +/-0.04 m) are byte-for-byte the
source values.

## Inertial assumptions -- read before trusting dynamics

The source model carries the STOCK Franka Hand inertials: hand body 0.73 kg,
each finger 0.1 kg with the stock finger inertia tensor. The FinRay finger
assembly (printed holder + soft TPU finger) is treated as mass-equivalent to a
stock finger. Nobody has weighed the real assembly; the hardware experiments
on the station ran with exactly this assumption. Total added mass 0.93 kg.

## Composite load at the flange (computed from this model)

Composite of {panda_hand, panda_leftfinger, panda_rightfinger}, taken about
the flange frame (`panda_link8`, mount transform Rz(-45 deg) included),
computed with drake from this URDF (`sil/fcisim` serves the same numbers,
recomputed from the parsed plant, in the robot state):

    m_total      0.93 kg
    F_x_Ctotal   [0.0030609, 0.0030609, 0.0391187] m        (flange frame)
    I_total      [[ 2.2769473e-03, -1.3666665e-03, -7.7592686e-05],
                  [-1.3666665e-03,  2.2769473e-03, -7.7592686e-05],
                  [-7.7592686e-05, -7.7592686e-05,  2.9243776e-03]] kg m^2
                 (about the COM, flange-frame axes)

These are also the values to configure in Franka Desk as the end-effector
load, so the firmware's own gravity compensation on hardware agrees with
this model.
