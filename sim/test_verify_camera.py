"""Test camera-based VERIFY (Phase 9 optional) and compare it against ground truth.

Two modes:
    --offline   uses MuJoCo segmentation + depth with BookDetector._pose (no YOLO weights needed),
                testing the full wrist-camera VERIFY pipeline (navigation, aim_camera, RGB-D,
                3D point projection, shelf/table checks, search-memory updates, negative cases).
    (default)   uses the trained YOLOv8n-seg BookDetector (perception/runs/books/weights/best.pt)
                and compares camera VERIFY against ground-truth VERIFY across positive and
                negative cases.

Usage (project root, venv active):
    python sim/test_verify_camera.py --offline
    python sim/test_verify_camera.py
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perception.detect import BOOKS, BookDetector  # noqa: E402
from sim.robot import Robot  # noqa: E402
from skills import interface as sk  # noqa: E402
from skills import search  # noqa: E402
from skills.manipulation import META  # noqa: E402
from skills.perception import Perception  # noqa: E402


class SimSegDetector(BookDetector):
    """Segmentation-render stand-in for YOLO, sharing BookDetector's camera math and 3D _pose."""

    def __init__(self, model):
        self.conf, self.device = 0.5, "cpu"
        self._T_tcp_cam = None
        cam = META["robot"]["wrist_cam"]
        self._ren = mujoco.Renderer(model, cam["height"], cam["width"])
        self._cam_name = META["robot"]["wrist_camera"]
        body_book = {model.body(f"book_{b}").id: k for k, b in enumerate(BOOKS)}
        self._geom_cls = np.array([body_book.get(model.geom_bodyid[g], -1) for g in range(model.ngeom)] + [-1])

    def detect(self, robot, rgb=None, depth=None, z_range=None):
        import cv2
        _, depth = robot.get_rgbd()
        self._ren.enable_segmentation_rendering()
        self._ren.update_scene(robot.d, camera=self._cam_name)
        cls_img = self._geom_cls[self._ren.render()[..., 0]]
        self._ren.disable_segmentation_rendering()
        K = robot.camera_intrinsics()
        T = self.camera_pose(robot)
        kernel = np.ones((7, 7), np.uint8)
        out = []
        for cls in np.unique(cls_img):
            if cls < 0:
                continue
            mask = cv2.erode((cls_img == cls).astype(np.uint8), kernel) > 0
            vs, us = np.nonzero(mask & (depth > 0.01) & (depth < 3.0))
            if len(us) < 50:
                continue
            z = depth[vs, us]
            pc = np.stack([(us - K[0, 2]) / K[0, 0] * z, -(vs - K[1, 2]) / K[1, 1] * z, -z], axis=1)
            pw = pc @ T[:3, :3].T + T[:3, 3]
            if z_range is not None:
                pw = pw[(pw[:, 2] > z_range[0]) & (pw[:, 2] < z_range[1])]
                if len(pw) < 50:
                    continue
            out.append(self._pose(BOOKS[int(cls)], 0.99, len(us), pw, T[:3, 3], robot.get_pose()[2]))
        return out


CASES = [
    ("shelf positive (S2-A1, Physics)", "physics", "S2-A1", True),
    ("shelf positive (S1-B1, Probability)", "prob", "S1-B1", True),
    ("shelf positive (S3-B4, Materials)", "materials", "S3-B4", True),
    ("shelf negative: wrong row (Physics in S2-B1?)", "physics", "S2-B1", False),
    ("shelf negative: wrong column (Physics in S2-A2?)", "physics", "S2-A2", False),
    ("table positive (Table B, Machine Learning)", "ml", "Table B", True),
    ("table positive (Table A, mid-table Calculus)", "calculus", "Table A", True),
    ("table negative: wrong table (ML on Table A?)", "ml", "Table A", False),
]


def run_cases(offline=False):
    m = mujoco.MjModel.from_xml_path(str(ROOT / "scene/library.xml"))
    d = mujoco.MjData(m)
    robot = Robot(m, d, pose_source="mcl")
    det = SimSegDetector(m) if offline else BookDetector()
    perc = Perception(detector=det, say=lambda s: None)

    checks = []
    for label, book, target, expected in CASES:
        robot.holding = None
        robot.reset()
        # Ground-truth VERIFY
        robot.perception = None
        sk.bind(robot, say=lambda s: None)
        gt = sk.verify(book, target)
        # Camera VERIFY (robot drives from start if needed)
        robot.perception = perc
        search.enable(robot)
        sk.bind(robot, say=lambda s: None)
        cam = sk.verify(book, target)
        match = (cam.success == gt.success == expected) and cam.data.get("source") == "camera"
        mem_ok = ((book in robot.memory and robot.memory[book]["where"] == (target[6:] if target.startswith("Table ") else target))
                  if expected else True)
        ok = match and mem_ok
        checks.append((f"{label}: gt={gt.success}, cam={cam.success} ({cam.message})", ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: gt={gt.success}, cam={cam.success} ({cam.message})", flush=True)

    # Held book & fallen book edge cases
    robot.holding = None
    robot.reset()
    robot.perception = perc
    sk.bind(robot, say=lambda s: None)
    robot.holding = "ml"
    r_held = sk.verify("ml", "Table B")
    r_other = sk.verify("physics", "S2-A1")
    checks.append((f"held target refused ({r_held.message})", not r_held.success and r_held.data.get("source") == "camera"))
    checks.append((f"cannot inspect while holding another book ({r_other.message})",
                   not r_other.success and r_other.data.get("source") == "camera"))

    # Fallen / knocked-flat book in a shelf compartment: ground truth & camera both say False
    robot.holding = None
    robot.reset()
    adr = m.jnt_qposadr[m.body("book_physics").jntadr[0]]
    d.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]  # lying flat instead of standing
    mujoco.mj_forward(m, d)
    robot.perception = None
    sk.bind(robot, say=lambda s: None)
    gt_flat = sk.verify("physics", "S2-A1")
    robot.perception = perc
    sk.bind(robot, say=lambda s: None)
    cam_flat = sk.verify("physics", "S2-A1")
    checks.append((f"fallen book in shelf: gt={gt_flat.success}, cam={cam_flat.success} ({cam_flat.message})",
                   (not gt_flat.success) and (not cam_flat.success)))
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use MuJoCo segmentation instead of YOLO weights")
    a = ap.parse_args()
    mode = "offline (MuJoCo seg + BookDetector._pose)" if a.offline else "live (YOLOv8n-seg)"
    print(f"Camera VERIFY vs ground truth ({mode})")
    checks = run_cases(offline=a.offline)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("RESULT:", "all passed" if all(ok for _, ok in checks) else "FAILED")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
