from mmengine.runner import TestLoop
from mmengine.runner.amp import autocast
from mmengine.registry import LOOPS
from typing import Sequence

import torch

from common.server_client import Client

    
@LOOPS.register_module()
class EdgeDeviceTestLoop(TestLoop):
    def __init__(
            self,
            runner,
            dataloader,
            evaluator=None,
            fp16: bool = False,
            device_cfg = None,
    ):
        super().__init__(runner=runner, dataloader=dataloader, evaluator=evaluator, fp16=fp16)

        self.client = Client(device_cfg)
        print("Connecting...")
        if not self.client.ping(): # Verify connection
            raise RuntimeError("Cannot connect to server!")
        else:
            print('Connected to Server')

    def run(self) -> dict:
        """Launch test."""
        #start the KD at edge
        self.client.reset_kd()

        self.runner.call_hook('before_test')
        self.runner.call_hook('before_test_epoch')
        self.runner.model.eval()

        print('Server Reset, Evaluation Started')
        for idx, data_batch in enumerate(self.dataloader):
            # send image to edge
            img = data_batch['inputs'][0]
            self.client.send_image_async(img)
            self.client.weight_update(self.runner.model)

            # run eval
            self.run_iter(idx, data_batch)

        # compute metrics
        metrics = self.evaluator.evaluate(len(self.dataloader.dataset))
        self.runner.call_hook('after_test_epoch', metrics=metrics)
        self.runner.call_hook('after_test')
        return metrics
    
    @torch.no_grad()
    def run_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """Iterate one mini-batch.

        Args:
            data_batch (Sequence[dict]): Batch of data from dataloader.
        """
        self.runner.call_hook(
            'before_test_iter', batch_idx=idx, data_batch=data_batch)
        # predictions should be sequence of BaseDataElement
        with autocast(enabled=self.fp16):
            outputs = self.runner.model.test_step(data_batch)
        self.evaluator.process(data_samples=outputs, data_batch=data_batch)
        self.runner.call_hook(
            'after_test_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)