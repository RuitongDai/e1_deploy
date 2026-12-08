"""Build the E1 Horse Flat scene from the training URDF."""

import argparse
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e1_hourse.config import (
    ACTION_SIZE,
    BASE_BODY,
    BASE_HEIGHT,
    CONTACT_FRICTION,
    EFFORT_LIMIT,
    FREE_JOINT,
    JOINT_NAMES,
    KD,
    KP,
    PHYSICS_DT,
    SCENE_PATH,
    URDF_PATH,
)


def build_scene(urdf_path: Path = URDF_PATH, output_path: Path = SCENE_PATH) -> Path:
    urdf_path, output_path = Path(urdf_path).resolve(), Path(output_path).resolve()
    urdf = ET.parse(urdf_path).getroot()
    extension = urdf.find("mujoco")
    if extension is None:
        extension = ET.SubElement(urdf, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    mesh_dir = urdf_path.parent / "meshes"
    compiler.attrib.update(
        meshdir=str(mesh_dir),
        strippath="true",
        discardvisual="false",
        fusestatic="false",
    )
    imported = mujoco.MjModel.from_xml_string(ET.tostring(urdf, encoding="unicode"))
    with tempfile.TemporaryDirectory(prefix="e1-horse-urdf-") as temp_dir:
        intermediate = Path(temp_dir) / "imported.xml"
        mujoco.mj_saveLastXML(str(intermediate), imported)
        scene = ET.parse(intermediate).getroot()

    scene.find("compiler").set("meshdir", os.path.relpath(mesh_dir, output_path.parent))
    for mesh in scene.findall("asset/mesh"):
        mesh.set("file", Path(mesh.attrib["file"]).name)

    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.attrib.update(
        timestep=str(PHYSICS_DT),
        gravity="0 0 -9.81",
        integrator="implicitfast",
        solver="Newton",
        iterations="100",
        ls_iterations="50",
        tolerance="1e-6",
        cone="pyramidal",
    )
    world = scene.find("worldbody")
    base = world.find(f"body[@name='{BASE_BODY}']")
    if base is None or not any(
        node.get("name") == FREE_JOINT
        and (node.tag == "freejoint" or node.get("type") == "free")
        for node in base
    ):
        raise ValueError(f"Expected the URDF free joint {FREE_JOINT} on {BASE_BODY}")
    base.set("pos", f"0 0 {BASE_HEIGHT}")

    # Keep authored collision shapes and use masks for robot-floor pairs only.
    friction = f"{CONTACT_FRICTION} 0.005 0.0001"
    for geom in world.iter("geom"):
        visual = geom.get("contype") == "0" and geom.get("conaffinity") == "0"
        geom.attrib.update(
            contype="0" if visual else "1",
            conaffinity="0",
            group="1" if visual else "3",
        )
        if not visual:
            geom.attrib.update(friction=friction, condim="3")

    asset = scene.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="floor_checker",
        type="2d",
        builtin="checker",
        width="128",
        height="128",
        rgb1="0.23 0.28 0.32",
        rgb2="0.32 0.37 0.41",
    )
    ET.SubElement(
        asset,
        "material",
        name="floor_material",
        texture="floor_checker",
        texrepeat="3 3",
    )
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.1",
        contype="0",
        conaffinity="1",
        friction=friction,
        material="floor_material",
    )
    ET.SubElement(world, "light", pos="0 -3 4", dir="0 0 -1", directional="true")

    actuators = ET.SubElement(scene, "actuator")
    for name, kp, kd, limit in zip(JOINT_NAMES, KP, KD, EFFORT_LIMIT):
        ET.SubElement(
            actuators,
            "position",
            name=f"servo_{name}",
            joint=name,
            kp=str(kp),
            kv=str(kd),
            forcelimited="true",
            forcerange=f"{-limit} {limit}",
        )

    ET.indent(scene)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent, suffix=".xml", delete=False
    ) as stream:
        staged_path = Path(stream.name)
    try:
        ET.ElementTree(scene).write(staged_path, encoding="utf-8", xml_declaration=True)
        checked = mujoco.MjModel.from_xml_path(str(staged_path))
        dimensions = (checked.nq, checked.nv, checked.nu)
        if dimensions != (7 + ACTION_SIZE, 6 + ACTION_SIZE, ACTION_SIZE):
            raise ValueError(
                f"Unexpected MuJoCo dimensions (nq, nv, nu) = {dimensions}"
            )
        staged_path.chmod(0o644)
        staged_path.replace(output_path)
    finally:
        staged_path.unlink(missing_ok=True)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF_PATH)
    parser.add_argument("--output", type=Path, default=SCENE_PATH)
    args = parser.parse_args()
    print(f"Scene written to {build_scene(args.urdf, args.output)}")
