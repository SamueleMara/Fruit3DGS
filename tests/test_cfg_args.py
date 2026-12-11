"""cfg_args records the model and the optimisation options of a run, and
render.py's reader (get_combined_args) still loads it."""
import os
import shutil
import sys
import tempfile
import unittest
from argparse import ArgumentParser, Namespace
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import (ModelParams, OptimizationParams, PipelineParams,  # noqa: E402
                       get_combined_args, write_cfg_args)


class CfgArgsTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write_training_cfg(self, extra=()):
        parser = ArgumentParser()
        lp, op = ModelParams(parser), OptimizationParams(parser)
        args = parser.parse_args(["-s", "/data/scene", "-m", self.tmp] + list(extra))
        write_cfg_args(self.tmp, lp.extract(args), op.extract(args))

    def test_optimisation_options_are_recorded(self):
        self._write_training_cfg(["--densify_grad_threshold", "1e-4", "--semantic_norm", "none"])
        with open(os.path.join(self.tmp, "cfg_args")) as f:
            cfg = eval(f.read())
        self.assertEqual(cfg.densify_grad_threshold, 1e-4)
        self.assertEqual(cfg.semantic_norm, "none")
        self.assertEqual(cfg.iterations, 30_000)
        self.assertEqual(cfg.source_path, os.path.abspath("/data/scene"))

    def test_render_reader_still_loads_model_options(self):
        self._write_training_cfg(["--semantic_activation", "sigmoid"])
        parser = ArgumentParser()
        lp, pp = ModelParams(parser, sentinel=True), PipelineParams(parser)
        parser.add_argument("--iteration", default=-1, type=int)
        with mock.patch.object(sys, "argv", ["render.py", "-m", self.tmp]):
            args = get_combined_args(parser)
        ds = lp.extract(args)
        self.assertEqual(ds.semantic_activation, "sigmoid")
        self.assertEqual(ds.source_path, os.path.abspath("/data/scene"))
        self.assertEqual(args.iteration, -1)

    def test_conflicting_groups_raise(self):
        with self.assertRaises(ValueError):
            write_cfg_args(self.tmp, SimpleNamespace(a=1), SimpleNamespace(a=2))


if __name__ == "__main__":
    unittest.main()
