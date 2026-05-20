import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from scipy import stats as st
from ..utils_attack import Attack



class DAG(Attack):
    def __init__(
        self,
        model,
        eps=8 / 255,
        alpha=2 / 255,
        steps=10,
        clamp_min = 0,
        clamp_max = 1,
        model_name=None,
    ):
        super().__init__("DAG", model)

        self.eps = eps
        self.steps = steps
        self.alpha = alpha
        self.supported_mode = ["default", "targeted"]
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.model_name = ''


    def forward(self, images, labels):
        images = images.clone().detach().to(images.device)
        labels = labels.clone().detach().to(images.device)
        adv_images = images.clone().detach().to(images.device)

        if labels.shape[1] == 19:
            fake_labels = labels + np.random.randint(1, 18)
            fake_labels[fake_labels == 19] = 0
            fake_labels[fake_labels == 20] = 1
            fake_labels[fake_labels == 21] = 2
            fake_labels[fake_labels == 22] = 3
            fake_labels[fake_labels == 23] = 4
            fake_labels[fake_labels == 24] = 5
            fake_labels[fake_labels == 25] = 6
            fake_labels[fake_labels == 26] = 7
            fake_labels[fake_labels == 27] = 8
            fake_labels[fake_labels == 28] = 9
            fake_labels[fake_labels == 29] = 10
            fake_labels[fake_labels == 30] = 11
            fake_labels[fake_labels == 31] = 12
            fake_labels[fake_labels == 32] = 13
            fake_labels[fake_labels == 33] = 14
            fake_labels[fake_labels == 34] = 15
            fake_labels[fake_labels == 35] = 16
            fake_labels[fake_labels == 36] = 17
            fake_labels[fake_labels == 37] = 18
            fake_labels[fake_labels > 255] = 255
        else:
            fake_labels = labels + np.random.randint(1, 20)
            fake_labels[fake_labels == 21] = 0
            fake_labels[fake_labels == 22] = 1
            fake_labels[fake_labels == 23] = 2
            fake_labels[fake_labels == 24] = 3
            fake_labels[fake_labels == 25] = 4
            fake_labels[fake_labels == 26] = 5
            fake_labels[fake_labels == 27] = 6
            fake_labels[fake_labels == 28] = 7
            fake_labels[fake_labels == 29] = 8
            fake_labels[fake_labels == 30] = 9
            fake_labels[fake_labels == 31] = 10
            fake_labels[fake_labels == 32] = 11
            fake_labels[fake_labels == 33] = 12
            fake_labels[fake_labels == 34] = 13
            fake_labels[fake_labels == 35] = 14
            fake_labels[fake_labels == 36] = 15
            fake_labels[fake_labels == 37] = 16
            fake_labels[fake_labels == 38] = 17
            fake_labels[fake_labels == 39] = 18
            fake_labels[fake_labels == 40] = 19
            fake_labels[fake_labels == 41] = 20
            fake_labels[fake_labels > 255] = 255

        loss = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')

        consume_time = 0
        for i in range(self.steps):

            torch.cuda.synchronize()
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter.record()

            adv_images_d = images.clone().detach()
            adv_images_d.requires_grad_()
            with torch.enable_grad():
                # if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                #     preds = self.model(adv_images_d, labels)
                # else:
                preds = self.model(adv_images_d)
                loss1 = loss(preds, labels)
                loss2 = loss(preds, fake_labels)

            grad1 = torch.autograd.grad(loss1, [adv_images_d], retain_graph=True)[0]
            grad2 = torch.autograd.grad(loss2, [adv_images_d], retain_graph=True)[0]

            rm = grad2 - grad1
            rm[(preds.argmax(1) == labels).unsqueeze(1).repeat([1, 3, 1, 1])] = 0

            rm_sum = rm.view(torch.numel(rm), -1)

            drm = (5 / torch.norm(rm_sum, p=float('inf'))) * rm
            drm = drm.view(adv_images_d.shape[0], adv_images_d.shape[1], adv_images_d.shape[2],
                           adv_images_d.shape[3])

            if i == 0:
                r = drm
            else:
                r += drm

            # adv_images = adv_images.detach() + drm.detach()
            adv_images = adv_images.detach() - self.alpha*torch.sign(drm.detach())

            # delta = adv_images - images
            # delta = torch.permute(delta, (0, 2, 3, 1))
            # delta = torch.clamp(delta, min=-torch.tensor(self.eps).to(images.device),
            #                     max=torch.tensor(self.eps).to(images.device))
            # delta = torch.permute(delta, (0, 3, 1, 2))
            #
            # adv_images = images + delta
            # adv_images = torch.permute(adv_images, (0, 2, 3, 1))
            # adv_images = torch.clamp(adv_images, torch.tensor(self.clamp_min).to(images.device),
            #                          torch.tensor(self.clamp_max).to(images.device)).detach()
            # adv_images = torch.permute(adv_images, (0, 3, 1, 2))

            if torch.count_nonzero(preds.argmax(dim=1)==labels) ==0:
                break

            ender.record()
            torch.cuda.synchronize()
            consume_time += starter.elapsed_time(ender)

        consume_time /=self.steps

        torch.cuda.synchronize()
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        starter.record()
        images = images + r
        images = torch.permute(images, (0, 2, 3, 1))
        images = torch.clamp(images, torch.tensor(self.clamp_min).to(images.device),
                                 torch.tensor(self.clamp_max).to(images.device)).detach()
        images = torch.permute(images, (0, 3, 1, 2))

        ender.record()
        torch.cuda.synchronize()
        consume_time +=starter.elapsed_time(ender)

        return images, consume_time
        # return adv_images