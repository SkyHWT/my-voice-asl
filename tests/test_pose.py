from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.local_model import prepare_pose, pose_file, load_local


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.xy=np.random.default_rng(42).uniform(.15,.7,(12,133,2))
        self.s=np.ones((12,133))

    def test_shape_and_uniform_shift_scale(self):
        a=prepare_pose(self.xy,self.s)
        b=prepare_pose(self.xy*.5+.25,self.s)
        self.assertEqual(a.shape,(12,207))
        self.assertEqual(a.dtype,np.float32)
        np.testing.assert_allclose(a,b,atol=1e-6)

    def test_missing_hand_points_are_zero(self):
        self.s[:,91:112]=0
        a=prepare_pose(self.xy,self.s)
        self.assertFalse(a[:,27:90].any())
        self.assertTrue(a[:,90:].any())

    def test_bad_geometry_fails_closed(self):
        with self.assertRaises(ValueError):
            prepare_pose(self.xy,self.s*0)
        with self.assertRaises(ValueError):
            prepare_pose(self.xy*0,self.s)
        with self.assertRaises(ValueError):
            prepare_pose(self.xy[:-1],self.s)
        self.xy[0,0,0]=float("inf")
        with self.assertRaises(ValueError):
            prepare_pose(self.xy,self.s)

    def test_npz_and_fail_before_loading_unknown_checkpoint(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            path=root/"synthetic.npz"
            np.savez(path,xy=self.xy[:,None],scores=self.s[:,None])
            np.testing.assert_array_equal(pose_file(path),prepare_pose(self.xy,self.s))
            with self.assertRaises(FileNotFoundError):
                load_local(root)
            (root/"all_data.pt").write_bytes(b"synthetic mismatch")
            with self.assertRaises(ValueError):
                load_local(root)


if __name__=="__main__":
    unittest.main()
