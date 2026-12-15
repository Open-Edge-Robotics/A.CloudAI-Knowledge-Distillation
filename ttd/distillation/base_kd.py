from pathlib import Path
import torch
import sys
import os
import time
import copy

parent_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(parent_dir))

from mmsegmentation.mmseg.utils import register_all_modules
register_all_modules()

from mmengine.registry import MODELS, DATASETS
from mmengine.registry.build_functions import build_from_cfg
from mmengine.config import Config, ConfigDict
from mmseg.datasets import BaseSegDataset
from mmengine.dataset import default_collate, Compose
from mmengine.runner import load_checkpoint

from .utils import save_image_with_count_cap, make_pseudo_gt_from_teacher
IMG_EXTS = {".png",".jpg"}

class Base_KD:
    def __init__(self, cfg, ckpt_path, img_path):
        self.cfg = cfg
        self.ckpt_path = ckpt_path
        self.img_path = img_path
        self.n = 1
        self.max_image = 100

        self.running = True
        self.load = False
        self.state_dict = None
        self.new_state_ready = False

    def _send_image(self, image_bytes):
        # Endpoint func when receiving image
        self.save_image(image_bytes)

    def _receive_weight(self):
        # Endpoint func for sending signal
        if self.new_state_ready:
            data = {'weight': self.state_dict}
            self.new_state_ready = False
        else:
            data = {'weight': None}
        return data
    
    def save_image(self, image_bytes):
        save_image_with_count_cap(image_bytes, self.img_path, max_images = self.max_image)

    def build_model(self):
        teacher_cfg = Config.fromfile(self.cfg.edge_model_config)
        student_cfg = Config.fromfile(self.cfg.device_model_config)

        teacher = MODELS.build(teacher_cfg.model)
        student = MODELS.build(student_cfg.model)
        return teacher, student
    
    def build_optimizer(self, model):
        params = []
        for n, p in model.named_parameters():
            if 'backbone' in n and p.requires_grad:
                # print(n)
                params.append(p)

        num_params = sum(p.numel() for p in params)
        print(f"[Optimizer] {len(params)} param groups, {num_params/1e6:.2f}M trainable")

        # optimizer = torch.optim.Adam(params, lr=0.00006, betas=(0.9, 0.999))
        # optimizer = torch.optim.Adam(params, lr=0.00006/8, betas=(0.9, 0.999))
        optimizer = torch.optim.SGD(params, lr = 0.0001, momentum=0.9, weight_decay=5e-4)

        return optimizer
    
    def save_student(self):
        """Save trainable parameters only.
        
        For PEFT: only adapters are saved (requires_grad=True).
        For standard: all trainable parameters are saved.
        """
        updated_state_dict = {}
        temp_model = copy.deepcopy(self.student)
        temp_model.eval()

        if hasattr(temp_model.backbone, 'switch_to_deploy'):
            deploy_time = time.time()
            temp_model.backbone.switch_to_deploy()
            print("[BaseKD] Switched backbone to deploy mode for saving in {:.2f} seconds.".format(time.time() - deploy_time))

        for n, p in temp_model.named_parameters():
            if 'backbone' in n:
                updated_state_dict[n] = p.detach().half().cpu()

        for n, buf in temp_model.named_buffers():
            if 'backbone' in n:
                if 'running_mean' in n or 'running_var' in n:
                    updated_state_dict[n] = buf.detach().half().cpu()
                else:
                    updated_state_dict[n] = buf.detach().half().cpu()
        
        # Simple logging
        if len(updated_state_dict) > 0:
            total_params = sum(p.numel() for p in updated_state_dict.values())
            size_mb = (total_params * 2) / (1024**2)
            print(f"[TTA] Saving {len(updated_state_dict)} Deployed Backbone params "
                  f"({total_params/1e6:.2f}M, ~{size_mb:.2f}MB)")
        
        self.state_dict = updated_state_dict
        self.new_state_ready = True

        del temp_model


    def list_images(self):
        img_dir = str(self.img_path)
        p = Path(img_dir)
        # print(f"Listing images in {p}")
        files = [x for x in sorted(p.iterdir()) if x.is_file() and x.suffix.lower() in IMG_EXTS]
        return files
    
    def _build_simple_pipeline(self):
        return [
            dict(type='LoadImageFromFile'),
            #dict(type='Resize', scale=(768, 768), keep_ratio=False), 
            dict(type='PackSegInputs')
        ]

    def build_data_batch_by_pipeline(self):
        teacher_cfg = Config.fromfile(self.cfg.edge_model_config)

        dataset_cfg = teacher_cfg.test_dataloader.dataset
        if dataset_cfg.get('type', None) == 'ConcatDataset':
            dataset_cfg = dataset_cfg['datasets'][0] 
        
        dataset_cfg.pipeline = self._build_simple_pipeline()
        dataset = DATASETS.build(
            dataset_cfg
        )

        img_paths = self.list_images()
        # print(f"Found {len(img_paths)} images")
        
        batch_size = 8
        if len(img_paths) > batch_size:
            items = []
            for p in img_paths[-batch_size:]:
                data_info = {"img_path": str(p), "seg_map_path": None}
                out = dataset.pipeline(data_info) 
                items.append(out)
            data_batch = default_collate(items)
        else:
            data_batch = []
        return data_batch


    def run_kd(self):
        # start kd in image folder
        t1 = time.time()
        self.teacher, self.student = self.build_model()
        self.optimizer = self.build_optimizer(self.student)
        load_checkpoint(self.teacher, self.cfg.edge_model_path)
        load_checkpoint(self.student, self.cfg.device_model_path)

        self.teacher.cuda()
        self.teacher.eval()

        self.student.cuda()
        self.student.train()
        print(f'Model loading took {time.time() - t1:.2f} seconds')

        self.load = True
        while self.running:
            t2 = time.time()
            data_batch_ = self.build_data_batch_by_pipeline()
            # print(f'data_batch_: {data_batch_}')
            if len(data_batch_) > 0:

                # print(f"Found {len(data_batch_['inputs'])} images for KD")
                # img_paths = [sample.img_path for sample in data_batch_['data_samples']]

                with torch.no_grad():
                    data_batch = self.teacher.data_preprocessor(data_batch_, training=False)
                    teacher_output = self.teacher.test_step(data_batch)
                pseudo_labels = make_pseudo_gt_from_teacher(teacher_output)

                data_batch = self.student.data_preprocessor(data_batch_, training=False)
                if 'data_samples' in data_batch:
                    for i in range(len(data_batch['data_samples'])):
                        # keep original metas, just replace gt
                        data_batch['data_samples'][i].gt_sem_seg = pseudo_labels[i]

                losses = self.student.loss(data_batch['inputs'], data_batch['data_samples'])
                parsed_losses, log_vars = self.student.parse_losses(losses)
                # print(losses)

                self.optimizer.zero_grad()
                parsed_losses.backward()
                self.optimizer.step()
                print(f"decoder losses:{parsed_losses}")
                self.save_student()

                # (Optional) delete processed images to prevent re-processing and save space
                # for p in img_paths:
                #     try:
                #         p_path = Path(p)
                #         if p_path.exists():
                #             p_path.unlink()
                #             print(f"Deleted trained image: {p_path.name}")
                #     except Exception as e:
                #         print(f"Error deleting {p}: {e}")

                # Memory cleanup
                del data_batch, teacher_output, pseudo_labels
                del losses, parsed_losses, log_vars
                torch.cuda.empty_cache()

                print(f"KD iteration took {time.time() - t2:.2f} seconds")
            time.sleep(0.5)


