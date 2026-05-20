import warnings
import sys
import math
import cv2
import torch
from tqdm import tqdm, trange
from attacker.fspgd import functions
from attacker.torchattack import DIFGSM, TIFGSM, NIFGSM
from attacker.DAG import DAG
import numpy as np
import torch.nn.functional as F
from PIL import Image
import os
from scipy import stats as st
import torch.nn as nn
from typing import Tuple, Callable, Optional


mid_output = None

def _get_backbone(m):
    # expects .pretrained (ResNetV1b) and .head (DeepLab head)
    assert hasattr(m, "pretrained") and hasattr(m, "head"), "Model must have .pretrained and .head"
    return m.pretrained

def _stem_seq(b):  # conv1->bn1->relu->maxpool
    return nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool)

def _slice_sequential(seq: nn.Sequential, end_inclusive: int) -> nn.Sequential:
    # 0..end_inclusive (inclusive)
    return nn.Sequential(*list(seq.children())[:end_inclusive+1])

def _slice_sequential_from(seq: nn.Sequential, start_exclusive: int) -> nn.Sequential:
    # (start_exclusive+1)..end (tail)
    tail = list(seq.children())[start_exclusive+1:]
    return nn.Sequential(*tail) if tail else nn.Identity()

def _parse_tap(spec: str) -> Tuple[str, Optional[int]]:
    """
    spec examples:
      'stem'
      'layer1'          (idx=None, tap BEFORE layer1[0])
      'layer3:2'        (tap AFTER layer3[2])
      'layer4'          (idx=None)
    """
    if "_" in spec:
        name, idx = spec.split("_")

        return name.strip(), int(idx)
    return spec.strip(), None

class DeepLabDynamicTap:
    """
    Build (feat_fn, head_from_features, logits_fn) for arbitrary tap, e.g. 'layer3:2'.
    - feat_fn(x) -> feature at tap
    - head_from_features(F) -> logits at tap-resolution via (remaining backbone tail + head)
    - logits_fn(x) -> full model logits
    """
    def __init__(self, deeplabv3_model, tap_spec: str):
        self.model = deeplabv3_model
        self.backbone = _get_backbone(deeplabv3_model)
        self.head = deeplabv3_model.head

        self.stem = _stem_seq(self.backbone)
        self.layer1 = self.backbone.layer1
        self.layer2 = self.backbone.layer2
        self.layer3 = self.backbone.layer3
        self.layer4 = self.backbone.layer4

        name, idx = _parse_tap(tap_spec)
        self.tap_name = name
        self.tap_idx = idx

        # Build prefix (up to tap inclusive) and tail (after tap to head)
        self.prefix, self.tail = self._build_prefix_and_tail(name, idx)

        # Wrap into callables
        self.feat_extractor = nn.Sequential(self.prefix)  # x -> F_tap
        self.tail_head = self._make_tail_head(self.tail, self.head)

    def _build_prefix_and_tail(self, name: str, idx: Optional[int]) -> Tuple[nn.Sequential, nn.Sequential]:
        """
        prefix: forward from input to *tap output*
        tail  : forward from tap output to logits input for head (includes remaining backbone blocks)
        """
        # Assemble blocks in order
        blocks = []

        # Helper to add whole layer
        def add_layer(seq):
            blocks.append(seq)

        # Helper to split a layer at idx: prefix += 0..idx, tail gets (idx+1..end)
        def split_layer(layer_seq: nn.Sequential, idx_inclusive: int):
            prefix_part = _slice_sequential(layer_seq, idx_inclusive)
            tail_part = _slice_sequential_from(layer_seq, idx_inclusive)
            return prefix_part, tail_part

        # Start with stem always present
        prefix = nn.Sequential(self.stem)
        tail = []


        # Build depending on tap location
        if name == "stem":
            # tap right after stem
            # tail must include layer1, layer2, layer3, layer4
            tail = [self.layer1, self.layer2, self.layer3, self.layer4]

        elif name == "layer1":
            if idx is None:
                # tap BEFORE layer1 (i.e., after stem)
                tail = [self.layer1, self.layer2, self.layer3, self.layer4]
            else:
                p, t = split_layer(self.layer1, idx)
                prefix.add_module("layer1_0_{}".format(idx), p)
                tail = [t, self.layer2, self.layer3, self.layer4]

        elif name == "layer2":
            # prefix includes stem + full layer1
            prefix.add_module("layer1", self.layer1)
            if idx is None:
                # tap BEFORE layer2
                tail = [self.layer2, self.layer3, self.layer4]
            else:
                p, t = split_layer(self.layer2, idx)
                prefix.add_module("layer2_0_{}".format(idx), p)
                tail = [t, self.layer3, self.layer4]

        elif name == "layer3":
            # prefix includes stem + layer1 + layer2
            prefix.add_module("layer1", self.layer1)
            prefix.add_module("layer2", self.layer2)
            if idx is None:
                # tap BEFORE layer3
                tail = [self.layer3, self.layer4]
            else:
                p, t = split_layer(self.layer3, idx)
                prefix.add_module("layer3_0_{}".format(idx), p)
                tail = [t, self.layer4]

        elif name == "layer4":
            # prefix includes stem + layer1 + layer2 + layer3
            prefix.add_module("layer1", self.layer1)
            prefix.add_module("layer2", self.layer2)
            prefix.add_module("layer3", self.layer3)
            if idx is None:
                # tap BEFORE layer4
                tail = [self.layer4]
            else:
                p, t = split_layer(self.layer4, idx)
                prefix.add_module("layer4_0_{}".format(idx), p)
                tail = [t]


        else:
            raise ValueError(f"Unsupported tap name: {name} (use 'stem', 'layer1', 'layer2', 'layer3', 'layer4', optionally ':idx')")

        tail_seq = nn.Sequential(*tail) if len(tail) > 0 else nn.Identity()
        return prefix, tail_seq

    @staticmethod
    def _make_tail_head(tail: nn.Sequential, head: nn.Module) -> nn.Module:
        # Combine remaining backbone tail and DeepLab head
        return nn.Sequential(tail, head)

    # -------- public callables --------
    @torch.no_grad()
    def feat_fn(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,3,H,W) -> F_tap: (B,C,Hf,Wf)
        """
        return self.feat_extractor(x)

    def head_from_features(self, F: torch.Tensor) -> torch.Tensor:
        """
        F: (B,C,Hf,Wf) -> logits_hw: (B,K,Hf,Wf)
        (requires grad ok)
        """
        return self.tail_head(F)

    @torch.no_grad()
    def logits_fn(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full model logits from input. Uses original backbone+head.
        Shape: (B,K,Hout,Wout)
        """
        # replicate model forward: stem->l1->l2->l3->l4->head
        b = self.backbone
        x1 = _stem_seq(b)(x)
        x1 = b.layer1(x1)
        x1 = b.layer2(x1)
        x1 = b.layer3(x1)
        x1 = b.layer4(x1)
        logits = self.head(x1)
        return logits


def get_source_layer(model, model_name, source_layer):
    layers = []
    if 'segformer' in model_name:
        layer_text = source_layer.split('-')
        model_backbone = model.segformer
    elif 'mask2former' in model_name:
        layer_text = source_layer.split('-')
        model_backbone = model.model
    else:
        layer_text = source_layer.split('_')
        try:
            model_backbone = model.pretrained
        except:
            model_backbone = model

    layer = model_backbone
    for i in layer_text:
        try:
            layer = getattr(layer, i)
        except:
            layer = layer[int(i)]
    layers.append(layer)
    return layers





class Trainer:
    """
    Trainer class that eases the training of a PyTorch model.
    Parameters
    ----------
    model : torch.nn.Module
        The model to train.
    criterion : torch.nn.Module
        Loss function criterion.
    optimizer : torch.optim
        Optimizer to perform the parameters update.
    epochs : int
        The total number of iterations of all the training
        data in one cycle for training the model.
    scaler : torch.cuda.amp
        The parameter can be used to normalize PyTorch Tensors
        using native functions more detail:
        https://pytorch.org/docs/stable/index.html.
    lr_scheduler : torch.optim.lr_scheduler
        A predefined framework that adjusts the learning rate
        between epochs or iterations as the training progresses.
    Attributes
    ----------
    train_losses_ : torch.tensor
        It is a log of train losses for each epoch step.
    val_losses_ : torch.tensor
        It is a log of validation losses for each epoch step.
    """

    def __init__(
            self,
            model,
            criterion,
            epochs,
            mode='adv_attack',
            metrics=None,
            initial_metrics=None,
            actual_metrics=None,
            logger=None,
            model_save_path='results/models',
            args=None,
            scaler=None,
            lr_scheduler=None,
            device=None,
            source_layer=None,
            num_classes=None,
            iteration=None,
            optimizer=None,
            model_name = None
    ):
        self.model_name = args.source_model
        self.criterion = criterion
        self.scaler = scaler
        self.lr_scheduler = lr_scheduler
        self.device = self._get_device(device)
        self.epochs = epochs
        self.logger = logger
        self.model = model.to(self.device)
        self.metrics = metrics
        self.model_save_path = model_save_path
        self.mIoU = 0.0
        self.mode = args.mode
        self.epsilon = args.epsilon
        # self.alpha = -1*args.alpha if self.targeted else args.alpha
        self.alpha = args.alpha
        self.iterations = args.iterations
        self.attack = args.attack
        self.num_classes = num_classes
        self.norm = args.norm
        self.targeted = args.targeted
        self.batch_size = None
        self.initial_metrics = initial_metrics
        self.actual_metrics = actual_metrics
        self.cosine = args.cosine
        self.data_name = args.dataset
        self.results_path = args.results_path
        self.iteration = iteration
        self.optimizer = optimizer
        self.part_ex = args.part_ex
        self.part_in = args.part_in

        if self.mode == 'adv_attack':
            self.source_layer = args.source_layer
        else:
            self.source_layer = None
        self.attack_imgs = []
        self.lamda = args.lamda
        if self.mode == 'trans_test':
            self.model_name = args.target_model
            self.target_model = args.target_model

        else:
            self.target_model = args.source_model
        self.feature_vis = args.feature_vis
        self.source_model = args.source_model

    def save_ckpt(self, epoch):
        torch.save({"epoch": epoch, "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "train_loss": self.train_losses_,
                    "val_loss": self.val_losses_,
                    "mIoU": self.mIoU},
                   self.model_save_path)

    # FGSM attack code
    def fgsm_attack(self, perturbed_image, data_grad, orig_image):
        # Collect the element-wise sign of the data gradient
        sign_data_grad = data_grad.sign()
        # Create the perturbed image by adjusting each pixel of the input image
        if self.targeted:
            sign_data_grad *= -1
        perturbed_image = perturbed_image.detach() + self.alpha * sign_data_grad
        # Adding clipping to maintain [0,1] range
        if self.norm == 'inf':
            delta = torch.clamp(perturbed_image - orig_image, min=-1 * self.epsilon, max=self.epsilon)
        elif self.norm == 'two':
            delta = perturbed_image - orig_image
            delta_norms = torch.norm(delta.view(self.batch_size, -1), p=2, dim=1)
            factor = self.epsilon / delta_norms
            factor = torch.min(factor, torch.ones_like(delta_norms))
            delta = delta * factor.view(-1, 1, 1, 1)
        perturbed_image = torch.clamp(orig_image + delta, 0, 1)
        # Return the perturbed image
        return perturbed_image

    def pgd_attack(self, model, images, labels, iterations, attack_method, std, mean, eps):
        model.eval()
        self.metrics.reset()
        if self.targeted:
            self.actual_metrics.reset()
            self.initial_metrics.reset()

        clamp_min = [-m / s for m, s in zip(mean, std)]
        clamp_max = [(1 - m) / s for m, s in zip(mean, std)]
        adv_examples = torch.zeros_like(images)

        def get_mid_output(m, i, o):
            global mid_output
            mid_output = o

        for i in range(images.shape[0]):
            image = images[i:i+1]
            label = labels[i:i+1]
            orig_image = image.clone()

            if 'fs' in attack_method:
                feature_layer = get_source_layer(model, self.source_model, self.source_layer)[0]
                h = feature_layer.register_forward_hook(get_mid_output)  # layer select


                if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                    orig_pred = model(image, label)
                    mid_original = torch.zeros(mid_output[0].size()).cuda()
                    if len(mid_original.size()) == 2:
                        mid_original = mid_original.unsqueeze(0)
                    mid_original.copy_(mid_output[0].unsqueeze(0))
                    import math
                    mid_original = mid_original.view(mid_original.size(0),
                                                     int(math.sqrt(mid_original.size(1))),
                                                     int(math.sqrt(mid_original.size(1))),
                                                     mid_original.size(2))
                else:
                    orig_pred = model(image)
                    mid_original = torch.zeros(mid_output.size()).cuda()
                    mid_original.copy_(mid_output)
                # mid_original = torch.nn.functional.normalize(mid_original, dim=1)  # original feature map normalize

            # initialize
            if self.norm == 'inf':
                image = functions.init_linf(
                    image,
                    epsilon=eps,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max
                )
            elif self.norm == 'two':
                image = functions.init_l2(
                    image,
                    epsilon=eps,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max
                )

            image.requires_grad = True

            if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                pred = model(image, labels)
            else:
                pred = model(image)

            if 'fs' in self.attack:

                if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                    mid_adv = torch.zeros(mid_output[0].size()).cuda()

                    if len(mid_adv.size()) == 2:
                        mid_adv = mid_adv.unsqueeze(0)
                    mid_adv.copy_(mid_output[0].unsqueeze(0))
                    import math
                    mid_adv = mid_adv.view(mid_adv.size(0),
                                           int(math.sqrt(mid_adv.size(1))),
                                           int(math.sqrt(mid_adv.size(1))),
                                           mid_adv.size(2))
                    # mid_adv = torch.nn.functional.normalize(mid_adv, dim=1)  # adversarial attack feature map
                else:
                    mid_adv = torch.zeros(mid_output.size()).cuda()
                    mid_adv.copy_(mid_output)
                    # mid_adv = torch.nn.functional.normalize(mid_adv, dim=1)  # adversarial attack feature map

            if "CrossEntropyLoss" in str(type(self.criterion)):
                loss = self.criterion(pred.float(), label.long())
            else:
                loss = self.criterion(pred.float(), label.float())

            for t in range(iterations):
                # attacker
                if self.attack == 'pgd':
                    # loss = functions.pgd_scale(
                    #     predictions=pred,
                    #     labels=label.long(),
                    #     loss=loss,
                    #     num_classes=self.num_classes,
                    #     targeted=self.targeted
                    # )
                    loss = loss.mean()
                    loss.backward(retain_graph=True)


                elif self.attack == 'cospgd':
                    loss = functions.cospgd_scale(
                        predictions=pred,
                        labels=label.long(),
                        loss=loss,
                        num_classes=self.num_classes,
                        targeted=self.targeted
                    )
                    loss = loss.mean()
                    loss.backward(retain_graph=True)

                elif self.attack == 'segpgd':
                    loss = functions.segpgd_scale(
                        predictions=pred,
                        labels=label,
                        loss=loss,
                        iteration=t,
                        iterations=self.iterations,
                        targeted=self.targeted
                    )
                    loss = loss.mean()
                    loss.backward(retain_graph=True)

                elif self.attack == 'fspgd':
                    loss = functions.partfspgd_scale(
                        mid_original=mid_original,
                        mid_adv=mid_adv,
                        cosine=self.cosine,
                        iteration=t,
                        iterations=self.iterations,
                        lamda=self.lamda,
                        part_ex=self.part_ex,
                        part_in=self.part_in
                    )
                    loss = loss.mean()
                grad = torch.autograd.grad(
                    loss, image, retain_graph=False, create_graph=False)[0]

                # clamp images
                if self.norm == 'inf':
                    image = functions.step_inf(
                        perturbed_image=image,
                        epsilon=eps,
                        data_grad=grad,
                        orig_image=orig_image,
                        alpha=self.alpha,
                        clamp_min=clamp_min,
                        clamp_max=clamp_max,
                        grad_scale=None
                    )
                elif self.norm == 'two':
                    image = functions.step_l2(
                        perturbed_image=image,
                        epsilon=eps,
                        data_grad=grad,
                        orig_image=orig_image,
                        alpha=self.alpha,
                        targeted=self.targeted,
                        clamp_min=clamp_min,
                        clamp_max=clamp_max,
                        grad_scale=None
                    )

                image.requires_grad = True

                if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                    pred = model(image, label)
                else:
                    pred = model(image)
                if 'fs' in self.attack:
                    if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                        mid_adv = torch.zeros(mid_output[0].size()).cuda()
                        if len(mid_adv.size()) == 2:
                            mid_adv = mid_adv.unsqueeze(0)
                        mid_adv.copy_(mid_output[0].unsqueeze(0))
                        import math
                        mid_adv = mid_adv.view(mid_adv.size(0),
                                               int(math.sqrt(mid_adv.size(1))),
                                               int(math.sqrt(mid_adv.size(1))),
                                               mid_adv.size(2))
                        # mid_adv = torch.nn.functional.normalize(mid_adv, dim=1)  # adversarial attack feature map
                    else:
                        mid_adv = torch.zeros(mid_output.size()).cuda()
                        mid_adv.copy_(mid_output)
                        # mid_adv = torch.nn.functional.normalize(mid_adv, dim=1)  # adversarial attack feature map
                if "CrossEntropyLoss" in str(type(self.criterion)):
                    loss = self.criterion(pred.float(), label.long())
                else:
                    loss = self.criterion(pred.float(), label.float())

            adv_examples[i] = image
        if 'fs' in attack_method:
            h.remove()
        return adv_examples


    def fit(self, train_loader=None, val_loader=None):
        """
        Fit the model using the given loaders for the given number
        of epochs.

        Parameters
        ----------
        train_loader :
        val_loader :
        """
        # attributes
        self.train_losses_ = torch.zeros(self.epochs)
        self.val_losses_ = torch.zeros(self.epochs)
        # ---- train process ----
        for epoch in trange(1, self.epochs + 1, desc='Traning Model on {} epochs'.format(self.epochs)):
            # train
            get_score = True
            if 'train' in self.mode:
                if 'robust' in self.mode:
                    get_score = True if epoch % 10 == 0 else False
                    self.robust_train_one_epoch(train_loader, epoch)


            if not self.mode == 'adv_attack' and get_score:
                # validate
                self.logger.info("start test...")
                self._evaluate(val_loader, epoch, self.model)

            if self.mode == 'adv_attack':
                self.adv_attack(val_loader, epoch)

            if get_score:
                score = self.metrics.get_results()
                if self.logger != None:
                    string = "epoch: " + str(epoch) + "   "
                    for item in score:
                        string += item + ": {}    ".format(score[item])
                    self.logger.info(string)
                if self.mode == 'adv_attack' or self.mode == 'test' or self.mode == 'trans_test':
                    break
                if score["Mean IoU"] > self.mIoU:
                    self.mIoU = score["Mean IoU"]
                    self.save_ckpt(epoch)



    @torch.inference_mode()
    def trans_test(self, data_loader, model=None, model_name=None):
        self.metrics.reset()
        model.cuda()
        model.eval()
        feature_path = os.path.join(self.results_path, '{}_{}'.format(model_name, 'feature_map'))
        pred_path = os.path.join(self.results_path, '{}'.format(model_name))

        def get_mid_output(m, i, o):
            global mid_output
            mid_output = o

        if self.feature_vis is True:
            feature_layer = get_source_layer(model, model_name,'layer3_10')[0]
            h = feature_layer.register_forward_hook(get_mid_output)  # layer select

        with tqdm(data_loader, unit=" validating-batch", colour="green") as evaluation:
            for i, (images, labels, name) in enumerate(evaluation):
                name = name[0]
                evaluation.set_description(f"Validation")
                images = self.attack_imgs[i].to(self.device)
                labels =  labels.to(self.device)

                if 'segformer' in model_name or 'mask2former' in model_name:
                    preds = model(images, labels)
                else:
                    preds = model(images)
                preds = F.softmax(preds, dim=1)

                if self.feature_vis is True:
                    if 'segformer' in model_name or 'mask2former' in model_name:
                        mid_original = torch.zeros(mid_output[0].size()).cuda()
                        mid_original.copy_(mid_output[0])
                        import math
                        mid_original = mid_original.view(mid_original.size(0),
                                                         int(math.sqrt(mid_original.size(1))),
                                                         int(math.sqrt(mid_original.size(1))),
                                                         mid_original.size(2))
                    else:
                        mid_original = torch.zeros(mid_output.size()).cuda()
                        mid_original.copy_(mid_output)

                    n, c, h, w = mid_original.size()
                    mid_original = torch.nn.functional.normalize(mid_original,
                                                                 dim=1)  # original feature map normalize
                    f_orig = torch.reshape(mid_original, (n, c, h * w))  # C X (H*W) reshape
                    del mid_original

                    W = torch.bmm(torch.transpose(f_orig, 1, 2), f_orig)

                    if self.num_classes == 19:
                        city_name = name.split('_')[0]
                        city_feature_path = os.path.join(feature_path, city_name)
                        if not os.path.exists(city_feature_path):
                            os.makedirs(city_feature_path)
                    else:
                        if not os.path.exists(feature_path):
                            os.makedirs(feature_path)

                    for i in range(W.size(1)):
                        pxl_cormap = torch.reshape(W[0][i], (h, w))
                        pxl_cormap_img = (pxl_cormap.detach().cpu().numpy() * 255).astype(np.uint8)
                        color_image = cv2.applyColorMap(pxl_cormap_img, cv2.COLORMAP_JET)
                        color_image = cv2.resize(color_image, (128, 128), interpolation=cv2.INTER_LINEAR)
                        if self.num_classes == 19:
                            cv2.imwrite(
                                os.path.join(city_feature_path, '{}_{}.png'.format(name, i)),
                                color_image)
                        else:
                            cv2.imwrite(
                                os.path.join(feature_path, '{}_{}.png'.format(name, i)),
                                color_image)

                    del W


                if "CrossEntropyLoss" in str(type(self.criterion)):
                    loss = self.criterion(preds.float(), labels.long())
                else:
                    loss = self.criterion(preds.float(), labels.float())

                self.metrics.update(labels.detach().cpu().numpy(), preds.detach().max(dim=1)[1].cpu().numpy())

                lp = torch.argmax(preds, dim=1)[0]

                if not os.path.exists(pred_path):
                    os.makedirs(pred_path)

                if self.data_name == 'pascal_voc':
                    # def colorize(gray, palette):
                    #     # gray: numpy array of the label and 1*3N size list palette
                    #     color = Image.fromarray(gray.astype(np.uint8)).convert('P')
                    #     color.putpalette(palette)
                    #     return color
                    #
                    # gray = np.uint8(lp)
                    # colors = np.loadtxt('/dev/hdd/es/FSPGD/requirements.txt').astype('uint8')
                    # color = colorize(gray, colors)
                    # color.save(f"{pred_path}/{name}")
                    Image.fromarray(data_loader.dataset.decode_target(lp.cpu().numpy())).save(f"{pred_path}/{name}")
                elif self.data_name == 'citys':
                    city = name.split('_')[0]

                    if not os.path.exists(os.path.join(pred_path, city)):
                        os.makedirs(os.path.join(pred_path, city))
                    pred = data_loader.dataset.decode_target(lp.cpu().numpy()).astype(np.uint8)
                    Image.fromarray(pred).save(f"{pred_path}/{city}/{name}.png")

        score = self.metrics.get_results()
        if self.logger != None:
            string = f"\n{model_name}\n"
            for item in score:
                string += item + ": {}    ".format(score[item])
            self.logger.info(string)



    @torch.inference_mode()
    def _evaluate(self, data_loader, epoch=None, model=None):
        self.metrics.reset()
        model.cuda()
        model.eval()
        feature_path = os.path.join(self.results_path, '{}_{}'.format(self.target_model, 'feature_map'))
        pred_path = os.path.join(self.results_path, '{}'.format(self.target_model))

        def get_mid_output(m, i, o):
            global mid_output
            mid_output = o


        # if self.feature_vis is True:
        #
        #     feature_layer = get_source_layer(model, self.model_name, self.source_layer)[0]
        #     h = feature_layer.register_forward_hook(get_mid_output)  # layer select

        losses = torch.zeros(len(data_loader))
        with tqdm(data_loader, unit=" validating-batch", colour="green") as evaluation:
            for i, (images, labels, name) in enumerate(evaluation):
                name = name[0]
                evaluation.set_description(f"Validation")
                images = images.to(self.device)
                labels =  labels.to(self.device)

                if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                    preds = model(images, labels)
                else:
                    preds = model(images)


                # if self.feature_vis is True:
                #     if 'segformer' in self.model_name or 'mask2former' in self.model_name:
                #         mid_original = torch.zeros(mid_output[0].size()).cuda()
                #         mid_original.copy_(mid_output[0])
                #         import math
                #         mid_original = mid_original.view(mid_original.size(0),
                #                                          int(math.sqrt(mid_original.size(1))),
                #                                          int(math.sqrt(mid_original.size(1))),
                #                                          mid_original.size(2))
                #     else:
                #         mid_original = torch.zeros(mid_output.size()).cuda()
                #         mid_original.copy_(mid_output)
                #
                #     n, c, h, w = mid_original.size()
                #     mid_original = torch.nn.functional.normalize(mid_original,
                #                                                  dim=1)  # original feature map normalize
                #     f_orig = torch.reshape(mid_original, (n, c, h * w))  # C X (H*W) reshape
                #     del mid_original
                #
                #     W = torch.bmm(torch.transpose(f_orig, 1, 2), f_orig)
                #
                #     if self.num_classes == 19:
                #         city_name = name.split('_')[0]
                #         city_feature_path = os.path.join(feature_path, city_name)
                #         if not os.path.exists(city_feature_path):
                #             os.makedirs(city_feature_path)
                #     else:
                #         if not os.path.exists(feature_path):
                #             os.makedirs(feature_path)
                #
                #     for i in range(W.size(1)):
                #         pxl_cormap = torch.reshape(W[0][i], (h, w))
                #         pxl_cormap_img = (pxl_cormap.detach().cpu().numpy() * 255).astype(np.uint8)
                #         color_image = cv2.applyColorMap(pxl_cormap_img, cv2.COLORMAP_JET)
                #         color_image = cv2.resize(color_image, (128, 128), interpolation=cv2.INTER_LINEAR)
                #         if self.num_classes == 19:
                #             cv2.imwrite(
                #                 os.path.join(city_feature_path, '{}_{}.png'.format(name, i)),
                #                 color_image)
                #         else:
                #             cv2.imwrite(
                #                 os.path.join(feature_path, '{}_{}.png'.format(name, i)),
                #                 color_image)
                #     del W

                if "CrossEntropyLoss" in str(type(self.criterion)):
                    loss = self.criterion(preds.float(), labels.long())
                else:
                    loss = self.criterion(preds.float(), labels.float())

                self.metrics.update(labels.detach().cpu().numpy(), preds.detach().max(dim=1)[1].cpu().numpy())

                lp = torch.argmax(preds, dim=1)[0]

                if not os.path.exists(pred_path):
                    os.makedirs(pred_path)

                if self.data_name == 'pascal_voc':
                    Image.fromarray(data_loader.dataset.decode_target(lp.cpu().numpy())).save(f"{pred_path}/{name}")
                elif self.data_name == 'citys':
                    city = name.split('_')[0]
                    if not os.path.exists(os.path.join(pred_path, city)):
                        os.makedirs(os.path.join(pred_path, city))
                    pred = data_loader.dataset.decode_target(lp.cpu().numpy()).astype(np.uint8)
                    Image.fromarray(pred).save(f"{pred_path}/{city}/{name}.png")

        score = self.metrics.get_results()
        if self.logger != None:
            string = f"{self.target_model}\n"
            for item in score:
                string += item + ": {}    ".format(score[item])
            self.logger.info(string)



    @torch.enable_grad()
    def adv_attack(self, data_loader, epoch):
        self.model.eval()
        self.metrics.reset()
        if self.targeted:
            self.actual_metrics.reset()
            self.initial_metrics.reset()
        losses = torch.zeros(len(data_loader))

        value_scale = 1
        mean = [0.485, 0.456, 0.406]
        # mean = [item * value_scale for item in mean]
        std = [0.229, 0.224, 0.225]
        # std = [item * value_scale for item in std]
        alpha = self.alpha * value_scale
        eps = [(self.epsilon*value_scale) / i for i in std]
        clamp_min = [-m / s for m, s in zip(mean, std)]
        clamp_max = [(value_scale - m) / s for m, s in zip(mean, std)]
        with tqdm(data_loader, unit=" validating-batch", colour="green") as evaluation:
            avg_consume_time = 0
            self.model.eval()
            for i, (images, labels, name) in enumerate(evaluation):
                # gradient_save = torch.zeros(self.iterations, dtype=torch.float32).to(self.device)
                # lex_save = torch.zeros(self.iterations, dtype=torch.float16).to(self.device)
                # lin_save = torch.zeros(self.iterations, dtype=torch.float16).to(self.device)
                name = name[0]
                evaluation.set_description(f"Validation")
                images, labels = images.to(self.device), labels.to(self.device)
                orig_labels = labels.clone()
                if self.targeted:
                    labels = torch.ones_like(labels)
                orig_image = images.clone().detach()

                # NI, TI, DI fgsm
                if 'fgsm' in self.attack:
                    if 'ti' in self.attack:
                        tifgsm = TIFGSM(
                            model=self.model,
                            eps=eps,
                            alpha=alpha,
                            steps=self.iterations,
                            clamp_min=clamp_min,
                            clamp_max=clamp_max,
                            model_name=self.source_model
                        )
                        images, consume_time = tifgsm(images, labels)
                    elif 'di' in self.attack:
                        difgsm = DIFGSM(
                            model=self.model,
                            eps=eps,
                            alpha=alpha,
                            steps=self.iterations,
                            clamp_min=clamp_min,
                            clamp_max=clamp_max,
                            model_name=self.source_model
                        )
                        images, consume_time = difgsm(images, labels)
                    elif 'ni' in self.attack:
                        nifgsm = NIFGSM(
                            model=self.model,
                            eps=eps,
                            alpha=alpha,
                            steps=self.iterations,
                            clamp_min=clamp_min,
                            clamp_max=clamp_max,
                            model_name=self.source_model
                        )

                        images, consume_time= nifgsm(images, labels)
                    avg_consume_time += consume_time

                elif 'pgd' in self.attack:
                    def get_mid_output(m, i, o):
                        global mid_output
                        mid_output = o

                    if 'fs' in self.attack or 'rp' in self.attack:

                        feature_layer = get_source_layer(self.model, self.source_model, self.source_layer)[0]
                        h = feature_layer.register_forward_hook(get_mid_output)  # layer select


                    if 'segformer' in self.source_model or 'mask2former' in self.source_model:
                        orig_preds = self.model(images, labels)
                    else:
                        orig_preds = self.model(images)

                    if 'rp' in self.attack:
                        # S = torch.ones_like(labels).to(self.device)  # 모든 픽셀을 True(1)로 초기화
                        # orig_idx = torch.argmax(orig_preds, dim=1)
                        # S[orig_idx != labels] = 0  # 초기부터 틀린 픽셀은 False(0)로 설정'

                        initial_preds = orig_preds.argmax(1)
                        # 초기 상태: 오답인 픽셀은 2(False), 정답인 픽셀은 0(True)으로 설정
                        S = (initial_preds != labels).long() * 2


                    if 'fs' in self.attack or 'rp' in self.attack:
                        if 'segformer' in self.source_model or 'mask2former' in self.source_model:
                            try:
                                mid_original = torch.zeros(mid_output[0].size()).cuda()
                                if len(mid_original.size()) == 2:
                                    mid_original.copy_(mid_output[0])
                                    mid_original = mid_original.unsqueeze(0)
                                else:
                                    mid_original.copy_(mid_output[0])
                                import math
                                mid_original = mid_original.view(mid_original.size(0),
                                                                 int(math.sqrt(mid_original.size(1))),
                                                                 int(math.sqrt(mid_original.size(1))),
                                                                 mid_original.size(2))
                            except:
                                mid_original = torch.zeros(mid_output[0].size()).cuda()
                                mid_original.copy_(mid_output[0])
                        else:
                            mid_original = torch.zeros(mid_output.size()).cuda()
                            mid_original.copy_(mid_output)

                        # mid_original = torch.nn.functional.normalize(mid_original, dim=1)  # original feature map normalize


                    #initialize
                    if self.norm == 'inf':
                        images = functions.init_linf(
                            images,
                            epsilon=eps,
                            clamp_min=clamp_min,
                            clamp_max=clamp_max
                        )
                    elif self.norm == 'two':
                        images = functions.init_l2(
                            images,
                            epsilon=eps,
                            clamp_min=clamp_min,
                            clamp_max=clamp_max
                        )
                    images.requires_grad = True

                    if 'segformer' in self.source_model or 'mask2former' in self.source_model:
                        preds = self.model(images, labels)
                    else:
                        preds = self.model(images)
                    # preds = F.softmax(preds, dim=1)

                    if 'fs' in self.attack or 'rp' in self.attack:
                        if 'segformer' in self.source_model or 'mask2former' in self.source_model:
                            try:
                                mid_adv = torch.zeros(mid_output[0].size()).cuda()
                                if len(mid_adv.size()) == 2:
                                    mid_adv.copy_(mid_output[0])
                                    mid_adv = mid_adv.unsqueeze(0)
                                else:
                                    mid_adv.copy_(mid_output[0])
                                import math
                                mid_adv = mid_adv.view(mid_adv.size(0),
                                                                 int(math.sqrt(mid_adv.size(1))),
                                                                 int(math.sqrt(mid_adv.size(1))),
                                                                 mid_adv.size(2))
                                # mid_adv = torch.nn.functional.normalize(mid_adv, dim=1)  # adversarial attack feature map
                            except:
                                mid_adv = torch.zeros(mid_output[0].size()).cuda()
                                mid_adv.copy_(mid_output[0])
                        else:
                            mid_adv = torch.zeros(mid_output.size()).cuda()
                            mid_adv.copy_(mid_output)
                            # mid_adv = mid_output.clone().detach().requires_grad_()
                            # mid_output.retain_grad()

                            # mid_adv = mid_adv.copy_(mid_output)
                            # mid_adv = torch.nn.functional.normalize(mid_adv, dim=1)  # adversarial attack feature map

                    if "CrossEntropyLoss" in str(type(self.criterion)):
                        loss = self.criterion(preds.float(), labels.long())
                    else:
                        loss = self.criterion(preds.float(), labels.float())

                    consume_time = 0

                    for t in range(self.iterations):
                        self.model.zero_grad()

                        #attacker
                        torch.cuda.synchronize()
                        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        starter.record()
                        if self.attack == 'pgd':
                            loss = functions.pgd_scale(
                                predictions=preds,
                                labels=labels.long(),
                                loss=loss,
                                num_classes=self.num_classes,
                                targeted=self.targeted
                            )
                            loss = loss.mean()
                            loss.backward(retain_graph=True)


                        elif self.attack == 'cospgd':
                            loss = functions.cospgd_scale(
                                predictions=preds,
                                labels=labels.long(),
                                loss=loss,
                                num_classes=self.num_classes,
                                targeted=self.targeted
                            )
                            loss = loss.mean()
                            loss.backward(retain_graph=True)

                        elif self.attack == 'segpgd':
                            loss = functions.segpgd_scale(
                                predictions=preds,
                                labels=labels,
                                loss=loss,
                                iteration=t,
                                iterations=self.iterations,
                                targeted=self.targeted
                            )
                            loss = loss.mean()
                            loss.backward(retain_graph=True)

                        elif self.attack == 'fspgd':
                            loss, grad_mid, lex, lin = functions.partfspgd_scale(
                                mid_original=mid_original,
                                mid_adv=mid_adv,
                                cosine=self.cosine,
                                iteration=t,
                                iterations=self.iterations,
                                lamda = self.lamda,
                                part_ex=self.part_ex,
                                part_in=self.part_in
                            )

                            # lex_save[t] = lex
                            # lin_save[t] = lin
                            # gradient_save[t] = grad_mid

                        elif self.attack == 'rppgd':
                            loss, S = functions.rppgd_scale(
                                predictions=preds,
                                labels=labels,
                                loss=loss,
                                mid_adv=mid_adv,
                                iteration=t,
                                iterations=self.iterations,
                                S=S
                            )

                        elif self.attack == 'fspgd_proposed':
                            loss =functions.fspgd_proposed(
                                orig_image,
                                self.model,
                                mid_original,
                                mid_adv, orig_preds,
                                preds
                            )

                        elif 'fspgd_pr2' in self.attack:
                            loss =functions.fspgd_pr2(
                                mode=self.attack.split('_')[-1], mid_orig=mid_original, mid_adv=mid_adv,
                            )

                        elif 'fspgd_pr3' in self.attack:
                            splitter = DeepLabDynamicTap(self.model, tap_spec="layer3_2")
                            feat_fn = splitter.feat_fn
                            head_from_features = splitter.head_from_features
                            loss = functions.fspgd_pr3(mode=self.attack.split('_')[-1],
                                                       mid_original= mid_original,
                                                       mid_adv=mid_adv,
                                                       head_from_features=head_from_features,
                                                       predictions=preds )


                        elif 'fspgd_pr4' in self.attack:
                            splitter = DeepLabDynamicTap(self.model, tap_spec="layer3_2")
                            feat_fn = splitter.feat_fn
                            head_from_features = splitter.head_from_features
                            loss = functions.fspgd_pr4(mode=self.attack.split('_')[-1],
                                                       mid_original= mid_original,
                                                       mid_adv=mid_adv,
                                                       head_from_features=head_from_features,
                                                       predictions=orig_preds )

                        grad = torch.autograd.grad(
                            loss,
                            inputs=images,
                            retain_graph=True,  # 둘 다 필요하면 그래프를 유지해야 함
                            create_graph=False
                        )[0]

                        # clamp images
                        if self.norm == 'inf':
                            images = functions.step_inf(
                                perturbed_image=images,
                                epsilon=eps,
                                data_grad=grad,
                                orig_image=orig_image,
                                alpha=alpha,
                                clamp_min=clamp_min,
                                clamp_max=clamp_max,
                                grad_scale=None
                            )
                        elif self.norm == 'two':
                            images = functions.step_l2(
                                perturbed_image=images,
                                epsilon=eps,
                                data_grad=images.grad,
                                orig_image=orig_image,
                                alpha=alpha,
                                targeted=self.targeted,
                                clamp_min=clamp_min,
                                clamp_max=clamp_max,
                                grad_scale=None
                            )
                        images = images.detach()
                        images.requires_grad = True

                        if 'segformer' in self.source_model or 'mask2former' in self.source_model:
                            preds = self.model(images, labels)
                        else:
                            preds = self.model(images)
                        preds = F.softmax(preds, dim=1)

                        if 'fs' in self.attack or 'rp' in self.attack:
                            if 'segformer' in self.source_model or 'mask2former' in self.source_model:
                                try:
                                    mid_adv = torch.zeros(mid_output[0].size()).cuda()
                                    if len(mid_adv.size()) == 2:
                                        mid_adv.copy_(mid_output[0])
                                        mid_adv = mid_adv.unsqueeze(0)
                                    else:
                                        mid_adv.copy_(mid_output[0])
                                    import math
                                    mid_adv = mid_adv.view(mid_adv.size(0),
                                                           int(math.sqrt(mid_adv.size(1))),
                                                           int(math.sqrt(mid_adv.size(1))),
                                                           mid_adv.size(2))
                                    # mid_adv = torch.nn.functional.normalize(mid_adv,dim=1)  # adversarial attack feature map
                                except:
                                    mid_adv = torch.zeros(mid_output[0].size()).cuda()
                                    mid_adv.copy_(mid_output[0])
                            else:
                                mid_adv = torch.zeros(mid_output.size()).cuda()
                                mid_adv.copy_(mid_output)
                                # mid_adv = torch.nn.functional.normalize(mid_adv,dim=1)  # adversarial attack feature map

                        if "CrossEntropyLoss" in str(type(self.criterion)):
                            loss = self.criterion(preds.float(), labels.long())
                        else:
                            loss = self.criterion(preds.float(), labels.float())

                        ender.record()
                        torch.cuda.synchronize()
                        consume_time += starter.elapsed_time(ender)
                    avg_consume_time += consume_time/self.iterations


                elif 'dag' in self.attack:
                    dag = DAG(
                        model=self.model,
                        eps=eps,
                        alpha=self.alpha,
                        steps=self.iterations,
                        clamp_min=clamp_min,
                        clamp_max=clamp_max
                    )
                    images, consume_time = dag(images, labels)
                    avg_consume_time += consume_time

                if 'fs' in self.attack or 'rp' in self.attack:
                    h.remove()

                if 'segformer' in self.source_model or 'mask2former' in self.source_model:
                    preds = self.model(images, labels)
                else:
                    preds = self.model(images)
                preds = F.softmax(preds, dim=1)

                loss = self.criterion(preds.float(), labels.long())
                # ----------------------------------------------------
                self.attack_imgs.append(images)
                adv_img = images[0].detach().cpu().numpy()

                for c, (mean_c, std_c) in enumerate(zip(mean, std)):
                    adv_img[c, :, :] *= std_c
                    adv_img[c, :, :] += mean_c
                if value_scale == 1:
                    adv_img = adv_img * 255
                adv_img = adv_img.transpose(1, 2, 0)
                adv_img = adv_img.astype(np.uint8)
                if not os.path.exists(os.path.join(self.results_path, 'example')):
                    os.makedirs(os.path.join(self.results_path, 'example'))
                if not os.path.exists(os.path.join(self.results_path, 'gradient')):
                    os.makedirs(os.path.join(self.results_path, 'gradient'))
                if not os.path.exists(os.path.join(self.results_path, 'loss_ex')):
                    os.makedirs(os.path.join(self.results_path, 'loss_ex'))
                if not os.path.exists(os.path.join(self.results_path, 'loss_in')):
                    os.makedirs(os.path.join(self.results_path, 'loss_in'))

                if self.data_name == 'pascal_voc':
                    Image.fromarray(adv_img).save(os.path.join(self.results_path, 'example/%s' % name))
                    # gradient_np = gradient_save.detach().cpu().numpy()
                    # del gradient_save
                    # np.save(os.path.join(self.results_path, 'gradient','%s.npy' % name[:-4]), gradient_np)
                    # lex_np = lex_save.detach().cpu().numpy()
                    # del lex_save
                    # np.save(os.path.join(self.results_path, 'loss_ex','%s.npy' % name[:-4]), lex_np)
                    # lin_np = lin_save.detach().cpu().numpy()
                    # del lin_save
                    # np.save(os.path.join(self.results_path, 'loss_in','%s.npy' % name[:-4]), lin_np)

                elif self.data_name == 'citys':
                    city = name.split('_')[0]
                    city_exp = os.path.join(self.results_path, 'example', city)
                    if not os.path.exists(city_exp):
                        os.makedirs(city_exp)
                    Image.fromarray(adv_img).save(os.path.join(city_exp, '%s' % name))

                loss = loss.mean()
                self.metrics.update(labels.detach().cpu().numpy(), preds.detach().max(dim=1)[1].cpu().numpy())

                if self.targeted:
                    self.actual_metrics.update(orig_labels.detach().cpu().numpy(),
                                               preds.detach().max(dim=1)[1].cpu().numpy())
                    self.initial_metrics.update(orig_preds.detach().max(dim=1)[1].cpu().numpy(),
                                                preds.detach().max(dim=1)[1].cpu().numpy())
                self.val_losses_[epoch - 1] = loss.item()
                evaluation.set_postfix(loss=loss.item())
                losses[i] = loss.item()

            total_consume_time = avg_consume_time/len(data_loader)
            # print(total_consume_time)
            consume_file = os.path.join(self.results_path, 'consumed.txt')
            f = open(consume_file, 'a')
            f.write(f'Total consume time: {total_consume_time:.8f} ms\n')
            f.close()

            self.val_losses_[epoch - 1] = losses.mean()


    def robust_train_one_epoch(self, data_loader, epoch):
        losses = torch.zeros(len(data_loader))

        std = [0.229, 0.224, 0.225]
        mean = [0.485, 0.456, 0.406]
        eps = [0.03 / i for i in std]

        with tqdm(data_loader, unit=" training-batch", colour="green") as training:
            for i, (images, labels, name) in enumerate(training):
                training.set_description(f"Epoch {epoch}")
                images, labels = images.to(self.device), labels.to(self.device)
                adv_images = self.pgd_attack(self.model, images, labels, iterations=self.iterations, attack_method=self.attack, std=std, mean=mean, eps=eps)

                self.model.train()

                # forward pass
                with torch.amp.autocast(device_type='cuda', enabled=self.scaler is not None):
                    # import ipdb;ipdb.set_trace()
                    orig_preds = self.model(images)
                    adv_preds = self.model(adv_images)


                    # import ipdb;ipdb.set_trace()
                    if "CrossEntropyLoss" in str(type(self.criterion)):
                        loss = self.criterion(orig_preds.float(), labels.long()) + self.criterion(adv_preds.float(), labels.long())
                        loss = loss.mean()
                    else:
                        loss = self.criterion(orig_preds.float(), labels.float()) + self.criterion(adv_preds.float(), labels.long())
                        loss = loss.mean()

                if not math.isfinite(loss):
                    msg = f"Loss is {loss}, stopping training!"
                    warnings.warn(msg)
                    sys.exit(1)
                # remove gradient from previous passes
                self.optimizer.zero_grad()
                # backprop
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                # parameters update
                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

                training.set_postfix(loss=loss.item())
                losses[i] = loss.item()

            self.train_losses_[epoch - 1] = losses.mean()


    def _get_device(self, _device):
        if _device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            msg = f"Device was automatically selected: {device}"
            warnings.warn(msg)
            return device
        return _device

    def _train_one_epoch(self, data_loader, epoch):
        self.model.train()
        losses = torch.zeros(len(data_loader))
        with tqdm(data_loader, unit=" training-batch", colour="green") as training:
            for i, (images, labels) in enumerate(training):
                training.set_description(f"Epoch {epoch}")
                images, labels = images.to(self.device), labels.to(self.device)
                # forward pass
                with torch.cuda.amp.autocast(enabled=self.scaler is not None):
                    # import ipdb;ipdb.set_trace()
                    preds = self.model(images)
                    # import ipdb;ipdb.set_trace()
                    if "CrossEntropyLoss" in str(type(self.criterion)):
                        loss = self.criterion(preds.float(), labels.long())
                    else:
                        loss = self.criterion(preds.float(), labels.float())
                if not math.isfinite(loss):
                    msg = f"Loss is {loss}, stopping training!"
                    warnings.warn(msg)
                    sys.exit(1)
                # remove gradient from previous passes
                self.optimizer.zero_grad()
                # backprop
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                # parameters update
                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

                training.set_postfix(loss=loss.item())
                losses[i] = loss.item()

            self.train_losses_[epoch - 1] = losses.mean()