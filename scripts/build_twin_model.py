"""Build the MuJoCo model of the right RH56 hand from the RH56DFX URDF description.

Source: https://github.com/ookkshirsagar/rh56dfx_description (MIT), commit ce567a7.
Only the collision meshes are copied (visual meshes are 20 MB). The wrist joints of the
description are fixed, because the RH56 in this project has no wrist.

Usage:
    git clone https://github.com/ookkshirsagar/rh56dfx_description /tmp/rh56dfx_description
    uv run --extra sim --with xacro python scripts/build_twin_model.py /tmp/rh56dfx_description
"""

import re
import shutil
import sys
from pathlib import Path

import mujoco
import xacro

OUT = Path(__file__).resolve().parent.parent / "inspire_teleop" / "twin" / "model"

# Hand actuator -> driven joint. The other finger joints follow through equality constraints.
DRIVEN = {
    "little": "little_1_joint",
    "ring": "ring_1_joint",
    "middle": "middle_1_joint",
    "index": "index_1_joint",
    "thumb_bend": "thumb_2_joint",
    "thumb_rotate": "thumb_1_joint",
}
# follower joint -> (leader joint, multiplier, offset), copied from the URDF <mimic> tags
MIMIC = {
    "thumb_3_joint": ("thumb_2_joint", 1.1425, 0.0),
    "thumb_4_joint": ("thumb_3_joint", 0.7508, 0.0),
    **{
        f"{f}_2_joint": (f"{f}_1_joint", 1.1169, -0.15)
        for f in ("index", "middle", "ring", "little")
    },
}
DARK = ("rubber", "pad", "tip")


def expand_urdf(source: Path) -> str:
    wrapper = source / "urdf" / "_right_twin.xacro"
    wrapper.write_text(
        '<?xml version="1.0"?>\n'
        '<robot name="rh56_right" xmlns:xacro="http://www.ros.org/wiki/xacro">\n'
        '  <xacro:include filename="rh56dfx_macro.xacro"/>\n'
        '  <xacro:rh56dfx_hand side="right" prefix=""/>\n'
        "</robot>\n"
    )
    try:
        urdf = xacro.process_file(str(wrapper)).toxml()
    finally:
        wrapper.unlink()
    urdf = re.sub(r"<visual>.*?</visual>", "", urdf, flags=re.S)
    urdf = re.sub(r"<mimic[^>]*/>", "", urdf)
    return urdf.replace("package://rh56dfx_description/meshes/right/collision/", "")


def build(source: Path) -> None:
    meshes = OUT / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    for stl in sorted((source / "meshes" / "right" / "collision").glob("*.STL")):
        shutil.copy(stl, meshes / stl.name)
    shutil.copy(source / "LICENSE", OUT / "LICENSE")

    # fusestatic would merge the fixed wrist bodies into the world, which MuJoCo 3.3 then writes
    # out without their poses; meshdir is resolved relative to the URDF file
    urdf = re.sub(
        r"(<robot[^>]*>)",
        r'\1<mujoco><compiler meshdir="meshes" fusestatic="false"/></mujoco>',
        expand_urdf(source),
        count=1,
    )
    tmp = OUT / "_build.urdf"
    tmp.write_text(urdf)
    try:
        spec = mujoco.MjSpec.from_file(str(tmp))
    finally:
        tmp.unlink()
    spec.modelname = "inspire_rh56_right"
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    for name in ("wrist_yaw_joint", "hand_base_joint"):
        spec.delete(spec.joint(name))
    for joint in spec.joints:
        joint.armature = 1e-4
    for follower, (leader, mult, offset) in MIMIC.items():
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.name1, eq.name2 = follower, leader
        eq.data[:5] = [offset, mult, 0, 0, 0]
        # the URDF limits stop at 0, but mimic gives the follower `offset` when the leader is open
        follower_range = spec.joint(follower).range
        follower_range[0] = min(follower_range[0], offset)
        spec.joint(follower).range = follower_range
    for actuator, joint in DRIVEN.items():
        lo, hi = spec.joint(joint).range
        act = spec.add_actuator()
        act.name = actuator
        act.target = joint
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=20.0, dampratio=1.0)
        act.ctrlrange = [lo, hi]
    for geom in spec.geoms:
        # MuJoCo collides convex hulls; the palm hull swallows the finger bases, so hand parts
        # never collide with each other (contype 2 / conaffinity 1) but still with objects.
        geom.contype, geom.conaffinity = 2, 1
        geom.name = geom.meshname.removeprefix("right_")
        mesh = geom.meshname
        geom.rgba = [0.12, 0.12, 0.12, 1] if any(k in mesh for k in DARK) else [0.92, 0.92, 0.92, 1]

    # the real thumb blocks the index and middle finger in a fist; only these pairs collide
    names = [g.name for g in spec.geoms]
    thumb = [n for n in names if n.startswith("thumb_") and n != "thumb_1"]
    fingers = [n for n in names if n.split("_")[0] in ("index", "middle")]
    for a in thumb:
        for b in fingers:
            pair = spec.add_pair()
            pair.geomname1, pair.geomname2 = a, b

    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.worldbody.add_light(pos=[0, -0.3, 0.6], dir=[0, 0.4, -1])
    spec.worldbody.add_camera(name="front", pos=[0, -0.45, 0.12], xyaxes=[1, 0, 0, 0, 0, 1])
    spec.compile()
    (OUT / "rh56_right.xml").write_text(spec.to_xml())
    print(f"wrote {OUT / 'rh56_right.xml'} and {len(list(meshes.iterdir()))} meshes")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
