import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from scipy import stats as st

from attacker.utils_attack import Attack


class DIFGSM(Attack):
    r"""
    DI2-FGSM in the paper 'Improving Transferability of Adversarial Examples with Input Diversity'
    [https://arxiv.org/abs/1803.06978]

    Distance Measure : Linf

    Arguments:
        model (nn.Module): model to attack.
        eps (float): maximum perturbation. (Default: 8/255)
        alpha (float): step size. (Default: 2/255)
        decay (float): momentum factor. (Default: 0.0)
        steps (int): number of iterations. (Default: 10)
        resize_rate (float): resize factor used in input diversity. (Default: 0.9)
        diversity_prob (float) : the probability of applying input diversity. (Default: 0.5)
        random_start (bool): using random initialization of delta. (Default: False)

    Shape:
        - images: :math:`(N, C, H, W)` where `N = number of batches`, `C = number of channels`,        `H = height` and `W = width`. It must have a range [0, 1].
        - labels: :math:`(N)` where each value :math:`y_i` is :math:`0 \leq y_i \leq` `number of labels`.
        - output: :math:`(N, C, H, W)`.

    Examples::
        >>> attack = torchattacks.DIFGSM(model, eps=8/255, alpha=2/255, steps=10, decay=0.0, resize_rate=0.9, diversity_prob=0.5, random_start=False)
        >>> adv_images = attack(images, labels)

    """

    def __init__(
        self,
        model,
        eps=8 / 255,
        alpha=2 / 255,
        steps=10,
        decay=0.0,
        resize_rate=0.9,
        diversity_prob=0.7,
        random_start=False,
        clamp_min = 0,
        clamp_max = 1,
        model_name=None
    ):
        super().__init__("DIFGSM", model)
        self.eps = eps
        self.steps = steps
        self.decay = decay
        self.alpha = alpha
        self.resize_rate = resize_rate
        self.diversity_prob = diversity_prob
        self.random_start = random_start
        self.supported_mode = ["default", "targeted"]
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.model_name = model_name


    def input_diversity(self, x):
        img_size = x.shape[-1]
        img_resize = int(img_size * self.resize_rate)

        # if self.resize_rate < 1:
        #     img_size = img_resize
        #     img_resize = x.shape[-1]

        # rnd = torch.randint(low=img_size, high=img_resize, size=(1,), dtype=torch.int32)
        # rescaled = F.interpolate(
        #     x, size=[rnd, rnd], mode="bilinear", align_corners=False
        # )
        # h_rem = img_resize - rnd
        # w_rem = img_resize - rnd
        # pad_top = torch.randint(low=0, high=h_rem.item(), size=(1,), dtype=torch.int32)
        # pad_bottom = h_rem - pad_top
        # pad_left = torch.randint(low=0, high=w_rem.item(), size=(1,), dtype=torch.int32)
        # pad_right = w_rem - pad_left

        rnd_h = np.random.randint(x.shape[2] - 30, x.shape[2],size=1)[0]
        rnd_w = np.random.randint(x.shape[3] - 30, x.shape[3],size=1)[0]

        rescaled = F.interpolate(
            x, size=[rnd_h, rnd_w], mode="bilinear", align_corners=False
        )
        h_rem = x.shape[2] - rnd_h
        w_rem = x.shape[3] - rnd_w
        pad_top = np.random.randint(0, h_rem, size=1)[0]
        pad_bottom = h_rem - pad_top
        pad_left = np.random.randint(0, w_rem, size=1)[0]
        pad_right = w_rem - pad_left

        padded = F.pad(
            rescaled,
            [pad_left.item(), pad_right.item(), pad_top.item(), pad_bottom.item()],
            value=0,
        )

        return padded if torch.rand(1) < self.diversity_prob else x

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)

        if self.targeted:
            target_labels = self.get_target_label(images, labels)

        loss = nn.CrossEntropyLoss(ignore_index=255)
        momentum = torch.zeros_like(images).detach().to(self.device)

        adv_images = images.clone().detach()

        if self.random_start:
            # Starting at a uniformly random point
            adv_images = adv_images + torch.empty_like(adv_images).uniform_(
                -self.eps, self.eps
            )
            adv_images = torch.clamp(adv_images, min=0, max=1).detach()
        consume_time = 0
        for _ in range(self.steps):
            torch.cuda.synchronize()
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter.record()

            adv_images.requires_grad = True
            if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                outputs = self.get_logits(self.input_diversity(adv_images), labels)
            else:
                outputs = self.get_logits(self.input_diversity(adv_images))

            # Calculate loss
            if self.targeted:
                cost = -loss(outputs, target_labels).mean()
            else:
                cost = loss(outputs, labels).mean()

            # Update adversarial images
            grad = torch.autograd.grad(
                cost, adv_images, retain_graph=False, create_graph=False
            )[0]

            grad = grad / torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True)
            grad = grad + momentum * self.decay
            momentum = grad

            adv_images = adv_images.detach() + self.alpha * grad.sign()
            delta = adv_images - images
            delta = torch.permute(delta, (0, 2, 3, 1))
            delta = torch.clamp(delta, min=-torch.tensor(self.eps).to(images.device), max=torch.tensor(self.eps).to(images.device))
            delta = torch.permute(delta, (0, 3, 1, 2))

            adv_images = images + delta
            adv_images = torch.permute(adv_images, (0, 2, 3, 1))
            adv_images = torch.clamp(adv_images, torch.tensor(self.clamp_min).to(images.device), torch.tensor(self.clamp_max).to(images.device)).detach()
            adv_images = torch.permute(adv_images, (0, 3, 1, 2))

            ender.record()
            torch.cuda.synchronize()
            consume_time += starter.elapsed_time(ender)

        return adv_images,  consume_time/self.steps



class NIFGSM(Attack):
    r"""
    NI-FGSM in the paper 'NESTEROV ACCELERATED GRADIENT AND SCALEINVARIANCE FOR ADVERSARIAL ATTACKS'
    [https://arxiv.org/abs/1908.06281], Published as a conference paper at ICLR 2020

    Distance Measure : Linf

    Arguments:
        model (nn.Module): model to attack.
        eps (float): maximum perturbation. (Default: 8/255)
        alpha (float): step size. (Default: 2/255)
        decay (float): momentum factor. (Default: 1.0)
        steps (int): number of iterations. (Default: 10)

    Shape:
        - images: :math:`(N, C, H, W)` where `N = number of batches`, `C = number of channels`,        `H = height` and `W = width`. It must have a range [0, 1].
        - labels: :math:`(N)` where each value :math:`y_i` is :math:`0 \leq y_i \leq` `number of labels`.
        - output: :math:`(N, C, H, W)`.

    Examples::
        >>> attack = torchattacks.NIFGSM(model, eps=8/255, alpha=2/255, steps=10, decay=1.0)
        >>> adv_images = attack(images, labels)

    """

    def __init__(
            self,
            model,
            eps=8 / 255,
            alpha=2 / 255,
            steps=10,
            decay=1.0,
            clamp_min = 0,
            clamp_max = 1,
            model_name =None,
        ):
        super().__init__("NIFGSM", model)
        self.eps = eps
        self.steps = steps
        self.decay = decay
        self.alpha = alpha
        self.supported_mode = ["default", "targeted"]
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.model_name = model_name


    def forward(self, images, labels):
        r"""
        Overridden.
        """

        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)

        if self.targeted:
            target_labels = self.get_target_label(images, labels)

        momentum = torch.zeros_like(images).detach().to(self.device)

        loss = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')

        adv_images = images.clone().detach()
        consume_time = 0
        for _ in range(self.steps):
            torch.cuda.synchronize()
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter.record()

            adv_images.requires_grad = True
            nes_images = adv_images + self.decay * self.alpha * momentum
            if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                outputs = self.get_logits(nes_images, labels)
            else:
                outputs = self.get_logits(nes_images)

            # Calculate loss
            if self.targeted:
                cost = -loss(outputs, target_labels)
            else:
                cost = loss(outputs, labels)


            # Update adversarial images
            grad = torch.autograd.grad(
                cost, adv_images, retain_graph=False, create_graph=False
            )[0]
            grad = self.decay * momentum + grad / torch.mean(
                torch.abs(grad), dim=(1, 2, 3), keepdim=True
            )
            momentum = grad
            adv_images = adv_images.detach() + self.alpha * grad.sign()

            delta = adv_images - images
            delta = torch.permute(delta, (0, 2, 3, 1))
            delta = torch.clamp(delta, min=-torch.tensor(self.eps).to(images.device), max=torch.tensor(self.eps).to(images.device))
            delta = torch.permute(delta, (0, 3, 1, 2))

            adv_images = images + delta
            adv_images = torch.permute(adv_images, (0, 2, 3, 1))
            adv_images = torch.clamp(adv_images, torch.tensor(self.clamp_min).to(images.device), torch.tensor(self.clamp_max).to(images.device)).detach()
            adv_images = torch.permute(adv_images, (0, 3, 1, 2))

            ender.record()
            torch.cuda.synchronize()
            consume_time += starter.elapsed_time(ender)
        return adv_images,  consume_time/self.steps




class TIFGSM(Attack):
    r"""
    TIFGSM in the paper 'Evading Defenses to Transferable Adversarial Examples by Translation-Invariant Attacks'
    [https://arxiv.org/abs/1904.02884]

    Distance Measure : Linf

    Arguments:
        model (nn.Module): model to attack.
        eps (float): maximum perturbation. (Default: 8/255)
        alpha (float): step size. (Default: 2/255)
        steps (int): number of iterations. (Default: 10)
        decay (float): momentum factor. (Default: 0.0)
        kernel_name (str): kernel name. (Default: gaussian)
        len_kernel (int): kernel length.  (Default: 15, which is the best according to the paper)
        nsig (int): radius of gaussian kernel. (Default: 3; see Section 3.2.2 in the paper for explanation)
        resize_rate (float): resize factor used in input diversity. (Default: 0.9)
        diversity_prob (float) : the probability of applying input diversity. (Default: 0.5)
        random_start (bool): using random initialization of delta. (Default: False)

    Shape:
        - images: :math:`(N, C, H, W)` where `N = number of batches`, `C = number of channels`, `H = height` and `W = width`. It must have a range [0, 1].
        - labels: :math:`(N)` where each value :math:`y_i` is :math:`0 \leq y_i \leq` `number of labels`.
        - output: :math:`(N, C, H, W)`.

    Examples::
        >>> attack = torchattacks.TIFGSM(model, eps=8/255, alpha=2/255, steps=10, decay=1.0, resize_rate=0.9, diversity_prob=0.7, random_start=False)
        >>> adv_images = attack(images, labels)

    """

    def __init__(
        self,
        model,
        eps=8 / 255,
        alpha=2 / 255,
        steps=10,
        decay=0.0,
        kernel_name="gaussian",
        len_kernel=15,
        nsig=3,
        resize_rate=0.9,
        diversity_prob=0.5,
        random_start=False,
        clamp_min=0,
        clamp_max=1,
        model_name=None,
    ):
        super().__init__("TIFGSM", model)
        self.eps = eps
        self.steps = steps
        self.decay = decay
        self.alpha = alpha
        self.resize_rate = resize_rate
        self.diversity_prob = diversity_prob
        self.random_start = random_start
        self.kernel_name = kernel_name
        self.len_kernel = len_kernel
        self.nsig = nsig
        self.stacked_kernel = torch.from_numpy(self.kernel_generation())
        self.supported_mode = ["default", "targeted"]
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.model_name = model_name

    def forward(self, images, labels):
        r"""
        Overridden.
        """

        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)

        if self.targeted:
            target_labels = self.get_target_label(images, labels)

        loss = nn.CrossEntropyLoss(ignore_index=255,reduction='mean')
        momentum = torch.zeros_like(images).detach().to(self.device)
        stacked_kernel = self.stacked_kernel.to(self.device)

        adv_images = images.clone().detach()

        if self.random_start:
            # Starting at a uniformly random point
            adv_images = adv_images + torch.empty_like(adv_images).uniform_(
                -self.eps, self.eps
            )
            adv_images = torch.clamp(adv_images, min=0, max=1).detach()
        consume_time = 0
        for _ in range(self.steps):
            torch.cuda.synchronize()
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter.record()

            adv_images.requires_grad = True
            if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                outputs = self.get_logits(self.input_diversity(adv_images), labels)
            else:
                outputs = self.get_logits(self.input_diversity(adv_images))
            # Calculate loss
            if self.targeted:
                cost = -loss(outputs, target_labels)
            else:
                cost = loss(outputs, labels)


            # Update adversarial images
            grad = torch.autograd.grad(
                cost, adv_images, retain_graph=False, create_graph=False
            )[0]
            # depth wise conv2d
            grad = F.conv2d(grad, stacked_kernel, stride=1, padding="same", groups=3)
            grad = grad / torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True)
            grad = grad + momentum * self.decay
            momentum = grad

            adv_images = adv_images.detach() + self.alpha * grad.sign()

            delta = adv_images - images
            delta = torch.permute(delta, (0, 2, 3, 1))
            delta = torch.clamp(delta, min=-torch.tensor(self.eps).to(images.device), max=torch.tensor(self.eps).to(images.device))
            delta = torch.permute(delta, (0, 3, 1, 2))

            adv_images = images + delta
            adv_images = torch.permute(adv_images, (0, 2, 3, 1))
            adv_images = torch.clamp(adv_images, torch.tensor(self.clamp_min).to(images.device), torch.tensor(self.clamp_max).to(images.device)).detach()
            adv_images = torch.permute(adv_images, (0, 3, 1, 2))
            ender.record()
            torch.cuda.synchronize()
            consume_time += starter.elapsed_time(ender)
        return adv_images, consume_time/self.steps

    def kernel_generation(self):
        if self.kernel_name == "gaussian":
            kernel = self.gkern(self.len_kernel, self.nsig).astype(np.float32)
        elif self.kernel_name == "linear":
            kernel = self.lkern(self.len_kernel).astype(np.float32)
        elif self.kernel_name == "uniform":
            kernel = self.ukern(self.len_kernel).astype(np.float32)
        else:
            raise NotImplementedError

        stack_kernel = np.stack([kernel, kernel, kernel])
        stack_kernel = np.expand_dims(stack_kernel, 1)
        return stack_kernel

    def gkern(self, kernlen=15, nsig=3):
        """Returns a 2D Gaussian kernel array."""
        x = np.linspace(-nsig, nsig, kernlen)
        kern1d = st.norm.pdf(x)
        kernel_raw = np.outer(kern1d, kern1d)
        kernel = kernel_raw / kernel_raw.sum()
        return kernel

    def ukern(self, kernlen=15):
        kernel = np.ones((kernlen, kernlen)) * 1.0 / (kernlen * kernlen)
        return kernel

    def lkern(self, kernlen=15):
        kern1d = 1 - np.abs(
            np.linspace((-kernlen + 1) / 2, (kernlen - 1) / 2, kernlen)
            / (kernlen + 1)
            * 2
        )
        kernel_raw = np.outer(kern1d, kern1d)
        kernel = kernel_raw / kernel_raw.sum()
        return kernel

    def input_diversity(self, x):
        img_size = x.shape[-1]
        img_resize = int(img_size * self.resize_rate)

        if self.resize_rate < 1:
            img_size = img_resize
            img_resize = x.shape[-1]

        rnd = torch.randint(low=img_size, high=img_resize, size=(1,), dtype=torch.int32)
        rescaled = F.interpolate(
            x, size=[rnd, rnd], mode="bilinear", align_corners=False
        )
        h_rem = img_resize - rnd
        w_rem = img_resize - rnd
        pad_top = torch.randint(low=0, high=h_rem.item(), size=(1,), dtype=torch.int32)
        pad_bottom = h_rem - pad_top
        pad_left = torch.randint(low=0, high=w_rem.item(), size=(1,), dtype=torch.int32)
        pad_right = w_rem - pad_left

        padded = F.pad(
            rescaled,
            [pad_left.item(), pad_right.item(), pad_top.item(), pad_bottom.item()],
            value=0,
        )

        return padded if torch.rand(1) < self.diversity_prob else x