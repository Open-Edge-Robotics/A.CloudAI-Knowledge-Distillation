default_scope='mmsegmentation'
_base_ = [
    '../_base_/models/rein_dinov3l_mask2former.py',
    '../_base_/datasets/acdc_1024x1024.py',
    '../../mmsegmentation/configs/_base_/default_runtime.py',
    ]
    
# dataset settings
img_ratios = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
tta_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(
        type='TestTimeAug',
        transforms=[[{
            'type': 'Resize',
            'scale_factor': 0.5,
            'keep_ratio': True
        }, {
            'type': 'Resize',
            'scale_factor': 0.75,
            'keep_ratio': True
        }, {
            'type': 'Resize',
            'scale_factor': 1.0,
            'keep_ratio': True
        }, {
            'type': 'Resize',
            'scale_factor': 1.25,
            'keep_ratio': True
        }, {
            'type': 'Resize',
            'scale_factor': 1.5,
            'keep_ratio': True
        }, {
            'type': 'Resize',
            'scale_factor': 1.75,
            'keep_ratio': True
        }],
            [{
                'type': 'RandomFlip',
                'prob': 0.0,
                'direction': 'horizontal'
            }, {
                'type': 'RandomFlip',
                'prob': 1.0,
                'direction': 'horizontal'
            }], [{
                'type': 'LoadAnnotations'
            }], [{
                'type': 'PackSegInputs'
            }]])
]
train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations"),
    dict(
        type="RandomChoiceResize",
        scales=[int(1024 * x * 0.1) for x in range(5, 21)],
        resize_type="ResizeShortestEdge",
        max_size=4096,
    ),
    dict(type="RandomCrop", crop_size=(1024, 1024), cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='ConcatDataset',
        datasets=[dict(
            type='CityscapesDataset',
            data_root='/home/demo-raeyo/Workspace/cloud-edge-collaborative-adaptation/data/cityscapes/',
            data_prefix=dict(
                img_path='leftImg8bit/train', seg_map_path='gtFine/train'),
            pipeline=train_pipeline),
        ]
    ))
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CityscapesDataset',
        data_root='/home/demo-raeyo/Workspace/cloud-edge-collaborative-adaptation/data/cityscapes/',
        data_prefix=dict(
            img_path='leftImg8bit/val', seg_map_path='gtFine/val'),
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='Resize', scale=(2048, 1024), keep_ratio=True),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs')
        ]))
cotta_pipeline = _base_.cotta_pipeline
test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='ConcatDataset',
        datasets = [
            # _base_.test_dataloader_clean.dataset,
            _base_.test_dataloader_fog.dataset,
            _base_.test_dataloader_night.dataset,
            _base_.test_dataloader_rain.dataset,
            _base_.test_dataloader_snow.dataset,
        ]))
test_evaluator = dict(
    type="DGIoUMetric",
    iou_metrics=["mIoU"],
    dataset_keys=["night/", "fog/", "snow/", "rain/"],
    mean_used_keys=["night/", "fog/", "snow/", "rain/"],
    prefix="test/",
)
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'],prefix='val/')
# test_evaluator = dict(type='CityscapesMetric', iou_metrics=['mIoU'], output_dir='./results/seg/', format_only=True,
#                       keep_results=True)
default_scope = 'mmseg'
max_iters = 40000
interval = 10000
optimizer = dict(type='AdamW', lr=0.00006, weight_decay=0.05, eps=1e-8, betas=(0.9, 0.999))
# optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer, clip_grad=None)
embed_multi = dict(lr_mult=1.0, decay_mult=0.0)
optim_wrapper = dict(
    constructor="PEFTOptimWrapperConstructor",
    optimizer=dict(
        type="AdamW", lr=0.00006, weight_decay=0.05, eps=1e-8, betas=(0.9, 0.999)
    ),
    paramwise_cfg=dict(
        custom_keys={
            "norm": dict(decay_mult=0.0),
            "query_embed": embed_multi,
            "level_embed": embed_multi,
            "learnable_tokens": embed_multi,
            "reins.scale": embed_multi,
        },
        norm_decay_mult=0.0,
    ),
)
# learning policy
param_scheduler = [
    dict(type="LinearLR", start_factor=1e-6, by_epoch=False, begin=0, end=10000),
    dict(
        type="PolyLR",
        eta_min=0.0,
        power=0.9,
        begin=10000,
        end=40000,
        by_epoch=False,
    ),
]
# training schedule for 40k iters
train_cfg = dict(
    type='IterBasedTrainLoop', max_iters=max_iters, val_interval=interval,)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    # logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    logger=dict(type='WandbLoggerHook', wandb_interval=1, init_kwargs=dict(project='PEFT')),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type="CheckpointHook", by_epoch=False, interval=4000, max_keep_ckpts=3
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
find_unused_parameters = True

randomness = dict(seed=304)


