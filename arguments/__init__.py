#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._depths = ""
        # Binary object masks (white = object) used as ground-truth RGB alpha.
        # Empty = legacy RGB loss. When set, the RGB loss composites both the
        # render and the target over the same random background each
        # iteration (utils/rgb_masking.py). Independent of --mask_dir.
        self.rgb_mask_dir = ""
        # Initial per-Gaussian semantic value of the SfM seed points when the
        # binary semantic masks (--mask_dir; not the instance masks) are given
        # (utils/semantic_init.py):
        #   "sfm_mask" -- 1 for points whose COLMAP observations in the masked
        #                 training images fall on mask pixels (vote fraction >=
        #                 semantic_init_vote): those are known to be object.
        #                 Every other point keeps the standard 0.5
        #                 (semantic_init_outside).
        #   "constant" -- 0.5 everywhere
        self.semantic_init = "sfm_mask"
        self.semantic_init_vote = 0.5
        self.semantic_init_outside = 0.5
        # Semantic field parameterisation (scene/gaussian_model.py):
        #   "sigmoid" -- each Gaussian stores a logit; the sigmoid is applied
        #       per Gaussian and the loss renders the probabilities, so S/A is
        #       a weighted mean of values in [0, 1]: no cancellation along a
        #       ray and no clamp (every pixel keeps its gradient).
        #   "render_sigmoid" -- each Gaussian stores a logit; the loss renders
        #       the logits and applies the sigmoid to the rendered pixel,
        #       sigmoid(S/A), so no pixel loses its gradient to a clamp, but
        #       logits of opposite sign can cancel along a ray.
        #   "none" -- each Gaussian stores the probability directly
        #       (unbounded, clamped in the loss; legacy).
        # Saved PLYs hold per-Gaussian probabilities in both cases.
        self.semantic_activation = "render_sigmoid"
        self._resolution = -1
        self._white_background = False
        self.train_test_exp = False
        self.data_device = "cuda"
        self.eval = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.025
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.exposure_lr_init = 0.01
        self.exposure_lr_final = 0.001
        self.exposure_lr_delay_steps = 0
        self.exposure_lr_delay_mult = 0.0
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_mask = 0.1  
        self.mask_weight_init = 0.01
        self.mask_weight_final = 1.0
        # Semantic mask loss renderer (see utils/semantic_supervision.py):
        #   "full" -- full-contributor CUDA feature rasterizer, exact front-to-back (default)
        #   "topk" -- top-K contributor record + Python compositing (as in the
        #             published paper; use it to reproduce the published results)
        self.semantic_render = "full"
        # Only for semantic_render="full": "coverage" (BCE on S/A weighted by A,
        # as in RigEuler3DGS) or "none" (BCE on clamp(S)).
        self.semantic_norm = "coverage"
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.depth_l1_weight_init = 1.0
        self.depth_l1_weight_final = 0.01
        self.random_background = False
        # Seed of the dedicated generator drawing the masked-RGB background.
        self.rgb_bg_seed = 2026
        self.optimizer_type = "default"
        
        super().__init__(parser, "Optimization Parameters")

def write_cfg_args(model_path, *groups):
    """Write the options of a run to <model_path>/cfg_args.

    The file holds one argparse Namespace repr, read back by get_combined_args
    (render.py) via eval. Extra keys there are harmless: readers extract only
    their own groups, and command-line values take precedence.

    Args:
        model_path: output folder of the run (must exist).
        *groups: extracted parameter groups (e.g. ModelParams, then
            OptimizationParams), each an object whose vars() are the options.

    Raises:
        ValueError if two groups give the same option different values.
    """
    merged = {}
    for group in groups:
        for key, value in vars(group).items():
            if key in merged and merged[key] != value:
                raise ValueError("option '{}' has conflicting values {!r} and {!r}".format(
                    key, merged[key], value))
            merged[key] = value
    with open(os.path.join(model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**merged)))


def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
