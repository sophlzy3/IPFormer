
import os
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

import misc
import torch
from mmcv import Config
from mmdet3d_plugin import *  # noqa: F401,F403 (kept as in original)
import pytorch_lightning as pl
from argparse import ArgumentParser
from LightningTools.pl_model import pl_model
from LightningTools.dataset_dm import DataModule
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.profiler import SimpleProfiler
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from datetime import datetime

current = datetime.now()
formatted_date = current.strftime('%d_%m_%H_%M')


def parse_config():
    parser = ArgumentParser()
    parser.add_argument('--config_path', default='./configs/IPFormer_config.py')
    parser.add_argument('--seed', type=int, default=7240)
    parser.add_argument('--log_folder', default='./logs/')
    parser.add_argument('--save_path', default=None)
    parser.add_argument('--test_mapping', action='store_true')
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--log_every_n_steps', type=int, default=1000)
    parser.add_argument('--check_val_every_n_epoch', type=int, default=1)
    parser.add_argument('--pretrain', action='store_true')
    parser.add_argument('--stage1_dir', default='./outputs/1st_stage/',
                        help='Where to find the stage-1 handoff checkpoint')
    parser.add_argument('--stage1_ckpt_name', default='ssc_onlyIPFormer.ckpt')
    parser.add_argument('--output_dir', default='./outputs/2nd_stage/',
                        help='Directory for stage-2 checkpoints and resume')
    parser.add_argument('--precision', type=int, default=16,
                        help='Use 16 for mixed precision to reduce GPU memory')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config_path)
    cfg.update(vars(args))
    return args, cfg


def setup_logger_and_profiler(save_dir, log_folder):
    tb_logger = pl_loggers.TensorBoardLogger(
        save_dir=os.path.join('logs', log_folder),
        name='tensorboard'
    )
    profiler = SimpleProfiler(dirpath=save_dir, filename="profiler.txt")
    return tb_logger, profiler


def setup_trainer(config, save_dir, monitor_metric, monitor_mode):
    num_gpu = torch.cuda.device_count()
    tb_logger, profiler = setup_logger_and_profiler(save_dir, config['log_folder'])

    checkpoint_callback = ModelCheckpoint(
        dirpath=save_dir,
        filename="IPFormer" + formatted_date + "_lr{lr:.6f}_{epoch:02d}_{" + monitor_metric + ":.4f}",
        monitor=monitor_metric,
        mode=monitor_mode,
        save_last=True,
        save_top_k=5,
    )

    trainer_kwargs = dict(
        max_steps=config.get("training_steps", None),
        max_epochs=config.get("max_epochs", 30),
        callbacks=[checkpoint_callback, LearningRateMonitor(logging_interval='step')],
        logger=tb_logger,
        profiler=profiler,
        num_sanity_val_steps=0,
        log_every_n_steps=config['log_every_n_steps'],
        check_val_every_n_epoch=config['check_val_every_n_epoch'],
        precision=config.get('precision', 16),
    )

    # Avoid DDP memory/process overhead on 1-GPU jobs.
    if num_gpu <= 1:
        trainer = pl.Trainer(
            accelerator='gpu',
            devices=1,
            sync_batchnorm=False,
            **trainer_kwargs,
        )
    else:
        trainer = pl.Trainer(
            devices=[i for i in range(num_gpu)],
            strategy=DDPStrategy(accelerator='gpu', find_unused_parameters=False),
            sync_batchnorm=True,
            **trainer_kwargs,
        )
    return trainer


if __name__ == '__main__':
    print("Stage 2 (PSC) Training Started!")
    args, config = parse_config()
    pl.seed_everything(config.seed)

    stage1_ckpt_name = config.get('stage1_ckpt_name', 'ssc_onlyIPFormer.ckpt')
    stage1_ckpt_path = os.path.join(config['stage1_dir'], stage1_ckpt_name)
    output_dir = config['output_dir']

    # Stage 2 flags
    config.model['ssc_only'] = False
    config.max_epochs = config.get('second_stage_epochs', 30)

    misc.check_path(output_dir)

    print(f"Initializing Stage 2 model from Stage 1 checkpoint: {stage1_ckpt_path}")
    model = pl_model.load_from_checkpoint(stage1_ckpt_path, config=config)

    data_dm = DataModule(config)
    trainer = setup_trainer(config, save_dir=output_dir,
                            monitor_metric='val/pq_dagger', monitor_mode='max')

    trainer.fit(model=model, datamodule=data_dm)
    trainer.test(model=model, datamodule=data_dm)

    print("✅ Stage 2 Training Finished")
