"""Train on a GRASP dataset and evaluate, or test a trained detector."""

import argparse
import os
from pathlib import Path

from .io import read, write
from .presets import PRESETS, ROOT, budget_code


def configuration(model,
                  budget,
                  data,
                  coco_root,
                  work_dir,
                  seed=3407,
                  backbone_checkpoint=None):
    from mmengine.config import Config

    cfg = Config.fromfile(str(ROOT / 'configs' / f'{model}.py'))
    cfg.work_dir = str(Path(work_dir).resolve())
    cfg.randomness = dict(seed=seed)
    cfg.launcher = 'pytorch' if 'RANK' in os.environ else 'none'
    cfg.data_root = str(Path(coco_root).resolve())
    cfg.train_dataloader.dataset.update(
        data_root='',
        ann_file=str(Path(data).resolve() / 'annotations.json'),
        data_prefix=dict(img=str(Path(data).resolve() / 'images') + '/'))
    for key in ('val_dataloader', 'test_dataloader'):
        cfg[key].dataset.data_root = cfg.data_root
    for key in ('val_evaluator', 'test_evaluator'):
        cfg[key].ann_file = str(
            Path(cfg.data_root) / 'annotations/instances_val2017.json')
    if backbone_checkpoint:
        cfg.model.backbone.init_cfg.checkpoint = str(
            Path(backbone_checkpoint).resolve())
    elif model == 'vitdet':
        cfg.model.backbone.init_cfg.checkpoint = str(
            ROOT / 'checkpoints/mae_pretrain_vit_base.pth')
    cfg.custom_hooks = [dict(type='CheckInvalidLossHook', interval=1)]
    return cfg


def loader_check(cfg, budget):
    """Count labels after raw parsing; positive subpixel boxes must survive."""
    from mmdet.registry import DATASETS
    from mmdet.utils import register_all_modules
    from mmengine.utils import import_modules_from_strings

    register_all_modules(init_default_scope=True)
    import_modules_from_strings(**cfg.custom_imports)
    options = dict(cfg.train_dataloader.dataset)
    options['pipeline'] = []
    dataset = DATASETS.build(options)
    count = sum(
        len(dataset.get_data_info(i)['instances'])
        for i in range(len(dataset)))
    if len(dataset) != PRESETS[budget]['images']:
        raise ValueError('Training loader changed the image budget')
    if count != PRESETS[budget]['targets']:
        raise ValueError(f'Training loader dropped labels: {count}')
    return dict(images=len(dataset), annotations=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('frcnn', 'vitdet'), required=True)
    parser.add_argument('--budget', type=budget_code, required=True)
    parser.add_argument('--coco-root', type=Path, required=True)
    parser.add_argument(
        '--data',
        type=Path,
        help='Directory containing annotations.json and images/')
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--backbone-checkpoint', type=Path)
    parser.add_argument('--checkpoint',
                        type=Path,
                        help='Test this trained detector; skip training')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only',
                        action='store_true',
                        help='Validate inputs and write the resolved config')
    parser.add_argument(
        '--smoke',
        action='store_true',
        help='Two training iterations and two validation images')
    args = parser.parse_args()
    if args.checkpoint and args.resume:
        parser.error('--checkpoint cannot be combined with --resume')
    if args.resume and args.smoke:
        parser.error('A smoke run cannot resume a full training run')
    data = args.data or ROOT / 'output' / f'coco_{args.budget}'
    suffix = 'test' if args.checkpoint else 'train'
    if args.smoke:
        suffix = 'smoke_' + suffix
    work_dir = args.work_dir or ROOT / 'output' / (
        f'{args.model}_{args.budget}_seed{args.seed}_{suffix}')
    cfg = configuration(args.model, args.budget, data, args.coco_root,
                        work_dir, args.seed, args.backbone_checkpoint)
    val_root = args.coco_root / 'val2017'
    val_ann = args.coco_root / 'annotations/instances_val2017.json'
    if not val_root.is_dir() or not val_ann.is_file():
        raise FileNotFoundError(
            'COCO val2017 images and annotations are required')
    if len(read(val_ann)['images']) != 5000:
        raise ValueError('Expected the complete 5000-image COCO val2017 split')
    if args.checkpoint:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(args.checkpoint)
        cfg.load_from = str(args.checkpoint.resolve())
        cfg.train_dataloader = cfg.train_cfg = cfg.optim_wrapper = None
        cfg.param_scheduler = None
    else:
        from .validate import validate
        validate(data, args.budget)
        audit = loader_check(cfg, args.budget)
        write(work_dir / 'loader_audit.json', audit)
        if args.model == 'vitdet' and not Path(
                cfg.model.backbone.init_cfg.checkpoint).is_file():
            raise FileNotFoundError(
                'Download the MAE backbone with scripts/download_backbones.sh '
                'or pass --backbone-checkpoint')
        cfg.resume = args.resume
        if not args.resume and (work_dir / 'last_checkpoint').exists():
            raise FileExistsError(
                'Existing training run: use --resume or a new --work-dir')
    if args.smoke and args.checkpoint:
        cfg.test_dataloader.dataset.indices = [0, 1]
        cfg.test_dataloader.num_workers = 0
        cfg.test_dataloader.persistent_workers = False
    elif args.smoke:
        cfg.train_cfg = dict(type='IterBasedTrainLoop',
                             max_iters=2,
                             val_interval=2)
        cfg.param_scheduler = []
        cfg.log_processor.by_epoch = False
        cfg.default_hooks.logger.interval = 1
        cfg.default_hooks.checkpoint.update(by_epoch=False, interval=2)
        cfg.val_dataloader.dataset.indices = [0, 1]
        cfg.val_dataloader.num_workers = 0
        cfg.val_dataloader.persistent_workers = False
        cfg.train_dataloader.num_workers = 0
        cfg.train_dataloader.persistent_workers = False
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg.dump(str(work_dir / 'config.py'))
    write(
        work_dir / 'protocol.json',
        dict(method='GRASP',
             model=args.model,
             budget=args.budget,
             seed=args.seed,
             smoke=args.smoke,
             mode='test_checkpoint'
             if args.checkpoint else 'train_then_evaluate',
             final_epoch=None if args.smoke else 264,
             batch_size=4,
             accumulative_counts=2,
             image_budget=PRESETS[args.budget]['images'],
             annotation_budget=PRESETS[args.budget]['targets']))
    if args.prepare_only:
        print(f'Validated inputs; config: {work_dir / "config.py"}')
        return
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    runner = Runner.from_cfg(cfg)
    if args.checkpoint:
        metrics = runner.test()
        if not metrics and not args.smoke:
            raise RuntimeError('Evaluation returned no COCO metrics')
        write(work_dir / 'metrics.json', dict(smoke=args.smoke,
                                              metrics=metrics))
    else:
        runner.train()  # The configured final validation is on COCO val2017.
        metrics = {
            key: float(value.current())
            for key, value in runner.message_hub.log_scalars.items()
            if key.startswith('val/coco/')
        }
        if not metrics and not args.smoke:
            raise RuntimeError('Final validation returned no COCO metrics')
        write(
            work_dir / 'metrics.json',
            dict(smoke=args.smoke,
                 final_epoch=runner.epoch,
                 final_iteration=runner.iter,
                 metrics=metrics))


if __name__ == '__main__':
    main()
