import logging
from dataclasses import asdict
from pprint import pformat

import torch
from common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from common.policies.factory import make_policy
from common.utils.random_utils import set_seed
from common.utils.utils import (
    get_safe_torch_device,
    init_devices,
    init_logging,
)
from configs import parser
from configs.eval_real_time_ours import EvalRealTimeOursPipelineConfig
from termcolor import colored


@parser.wrap()
def eval_main(cfg: EvalRealTimeOursPipelineConfig):
    logging.info(pformat(asdict(cfg)))
    if cfg.use_devices:
        _piper, cam = init_devices(cfg)

        cam["wrist_rs_cam"]
        cam["exo_rs_cam"]
        cam["table_rs_cam"]
    else:
        pass

    get_safe_torch_device(cfg.policy.device, log=True)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(cfg.seed)

    logging.info(
        colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}"
    )

    logging.info("Creating dataset")
    train_dataset_meta = LeRobotDatasetMetadata(
        cfg.train_dataset.repo_id,
        cfg.train_dataset.root,
        revision=cfg.train_dataset.revision,
    )

    logging.info("Making policy.")

    make_policy(
        cfg=cfg.policy,
        ds_meta=train_dataset_meta,
    )
    # policy_bf16 = make_policy(
    #     cfg=cfg.policy,
    #     ds_meta=train_dataset_meta,
    #     bf16 = True
    # )



if __name__ == "__main__":
    init_logging()
    eval_main()
