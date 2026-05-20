import sys, os
sys.path.append('implementation')
sys.path.append("..")
from model.model.losses import DiceLoss
from model.utils.trainer import Trainer
from model.utils.reproducibility import set_seed
from torch.utils.data import DataLoader
import torch.nn as nn
import torch
import argparse
from core.utils.lr_scheduler import WarmupPolyLR

from transformers import AutoImageProcessor, SegformerForSemanticSegmentation, MaskFormerForInstanceSegmentation, Mask2FormerForUniversalSegmentation

from metrics import StreamSegMetrics

import logging


from torchvision import transforms
from core.data.dataloader import get_segmentation_dataset
from core.utils.distributed import make_data_sampler, make_batch_data_sampler

from core.models.model_zoo import get_segmentation_model


def get_args_parser():
    """
    Parse arguments
    """

    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--source_model', type=str)
    parser.add_argument('--target_model', type=str)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)

    parser.add_argument('--model', type=str)

    parser.add_argument('--local_rank', type=int, default=0)

    parser.add_argument('--pretrained_data', type=str, default='citys',
                        choices=['pascal_voc', 'pascal_aug', 'ade20k', 'citys', 'sbu'],
                        help='dataset name (default: pascal_voc)')
    parser.add_argument('--pt', type=str, default='./../pretrained_model',
                        help='Path of pretrained model to be adversarially attacked')
    parser.add_argument('--pretrained', type=bool, default=False, help='you can train models in https://github.com/Tramac/awesome-semantic-segmentation-pytorch')

# Dataset parameters
    parser.add_argument('--dataset', type=str, default='citys',
                        choices=['pascal_voc', 'pascal_aug', 'ade20k', 'citys', 'sbu'],
                        help='dataset name (default: pascal_voc)')

    parser.add_argument('--data_root', default='./../datasets/citys', type=str, help='root of dataset to train/eval on')
    parser.add_argument("--download", action='store_true', default=False, help="download datasets")
    parser.add_argument('--base-size', type=int, default=520, help='base image size')
    parser.add_argument('--crop_size', default=513, type=int, help='crop_size for training')
    parser.add_argument('--crop_val', action='store_true', default=True, help='To crop  val images or not')
    parser.add_argument('--workers', '-j', type=int, default=4, metavar='N', help='dataloader threads')

# training hyper params
    parser.add_argument('--jpu', action='store_true', default=False,
                        help='JPU')
    parser.add_argument('--use-ohem', type=bool, default=False,
                        help='OHEM Loss for cityscapes dataset')
    parser.add_argument('--aux', action='store_true', default=False,
                        help='Auxiliary loss')
# * Save dir
    parser.add_argument('--save', default='results', type=str, help='directory to save models')

    # * Loss
    parser.add_argument('--loss', type=str, default='cross_entropy',
                        help='Loss Criteria')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='momentum (default: 0.9)')
    parser.add_argument('--weight-decay', type=float, default=1e-4, metavar='M',
                        help='w-decay (default: 5e-4)')
    parser.add_argument('--warmup-iters', type=int, default=0,
                        help='warmup iters')
    parser.add_argument('--warmup-factor', type=float, default=1.0 / 3,
                        help='lr = warmup_factor * lr')
    parser.add_argument('--warmup-method', type=str, default='linear',
                        help='method of warmup')
    # * Large transposed convolution kernels, plots and FGSM attack
    parser.add_argument('-it', '--iterations', type=int, default=3,
                        help='number of iterations for adversarial training')
    parser.add_argument('-at', '--attack', type=str, default='cospgd', choices={'fgsm', 'cospgd', 'segpgd', 'pgd', 'fspgd', 'ni_fgsm', 'ti_fgsm', 'di_fgsm', 'dag'},
                        help='Which adversarial attack')
    parser.add_argument('-ep', '--epsilon', type=float, default=0.03,
                        help='number of iterations for adversarial attack')
    parser.add_argument('-a', '--alpha', type=float, default=0.01,
                        help='number of iterations for adversarial attack')
    parser.add_argument('-nr', '--norm', type=str, default="inf", choices={'inf', 'two', 'one'},
                        help='lipschitz continuity bound to use')
    parser.add_argument('-tar', '--targeted', type=str, default="False", choices={'False', 'True'},
                        help='use a targeted attack or not')
    parser.add_argument('-feature_vis','--feature_vis', default=False)

    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-4, type=float)
    parser.add_argument('--lr_regression', default=2e-4, type=float)
    parser.add_argument('--lr_decay_rate', default=0.99, type=float)
    parser.add_argument('-m', '--mode', type=str, default='robust_train', choices={'adv_attack', 'trans_test', 'test' ,'robust_train'},
                        help='What to do?')
    parser.add_argument('-source_layer', '--source_layer', type=str, default='layer3_2')
    parser.add_argument('-cosine', '--cosine', type=float, default=3)
    parser.add_argument('-lamda', '--lamda', type=float, default=1)
    return parser

def get_logger(save_folder):
    log_path = str(save_folder) + '/log.log'
    logging.basicConfig(filename=log_path, filemode='a')
    logger_name = "main-logger"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    fmt = "[%(asctime)s %(levelname)s %(filename)s line %(lineno)d %(process)d] %(message)s"
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    return logger


def get_dataset(opts, attack_root=None):
    """ Dataset And Augmentation
    """

    if opts.dataset == 'voc2012':
        train_transform = transforms.Compose([
            # et.ExtResize(size=opts.crop_size),
            transforms.RandomResizedCrop(size=opts.crop_size,scale= (0.5, 2.0)),
            transforms.RandomCrop(size=(opts.crop_size, opts.crop_size), pad_if_needed=True),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),

        ])
        if opts.crop_val:
            val_transform = transforms.Compose([
                transforms.Resize(opts.crop_size),
                transforms.CenterCrop(opts.crop_size),
                transforms.ToTensor(),
                transforms.Normalize([.485, .456, .406], [.229, .224, .225]),

            ])
        else:
            val_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([.485, .456, .406], [.229, .224, .225]),

            ])
    if opts.dataset == 'citys':
        train_transform = transforms.Compose([
            # et.ExtResize( 512 ),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
            transforms.RandomCrop(size=(opts.crop_size, opts.crop_size)),
            transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
            transforms.RandomHorizontalFlip(),

        ])
        val_transform = transforms.Compose([
            # transforms.Resize(opts.crop_size),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),

        ])

    # data_transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    # ])
    if 'train' in opts.mode:

        train_dataset = get_segmentation_dataset(opts.dataset,  root=opts.data_root, split='train', mode='train', transform=train_transform, crop_size=opts.crop_size)
        train_sampler = make_data_sampler(train_dataset, False, opts.distributed)
        train_batch_sampler = make_batch_data_sampler(train_sampler, images_per_batch=1)

        val_dataset = get_segmentation_dataset(opts.dataset,  root=opts.data_root,split='val', mode='val', transform=val_transform, crop_size=opts.crop_size)
        val_sampler = make_data_sampler(val_dataset, False, opts.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=1)

        return train_dataset, train_batch_sampler, val_dataset, val_batch_sampler

    elif 'trans_test' == opts.mode:
        val_dataset = get_segmentation_dataset(opts.dataset, root=opts.data_root, split='val', mode='val',  transform=val_transform, crop_size=opts.crop_size,
                                               attack_root=attack_root)
        val_sampler = make_data_sampler(val_dataset, False, opts.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=1)
        return val_dataset, val_batch_sampler

    else:
        val_dataset = get_segmentation_dataset(opts.dataset,  root=opts.data_root, split='val', mode='val',  transform=val_transform, crop_size=opts.crop_size)
        val_sampler = make_data_sampler(val_dataset, False, opts.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=1)
        return val_dataset, val_batch_sampler



def main(args):
    """ device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed) """
    set_seed(args.seed)

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.num_gpus = num_gpus
    args.distributed = num_gpus > 1

    if args.iterations ==1:
        args.alpha = args.epsilon

    if (args.mode == 'trans_test') or (args.mode == 'adv_attack'):
        if args.attack == 'fspgd':
            args.results_path = 'results/{}_{}_{}_lamda{}_cos{}'.format(args.attack, args.source_model, args.source_layer, args.lamda, args.cosine)
        else:
            args.results_path = 'results/{}_{}'.format(args.attack, args.source_model)
    elif args.mode == 'robust_train':
        if args.attack == 'fspgd':
            args.results_path = 'results/robust_train/{}_{}_{}_lamda{}_cos{}'.format(args.attack, args.model, args.source_layer, args.lamda, args.cosine)
        else:
            args.results_path = 'results/robust_train/{}_{}'.format(args.attack, args.model)
    else:
        args.results_path = 'results/{}'.format(args.model)

    if not os.path.exists(args.results_path):
        os.makedirs(args.results_path)

    logger = get_logger(args.results_path)

    tmp = args.targeted
    if tmp == 'True':
        args.targeted = True
    elif tmp =='False':
        args.targeted = False

    for arg, value in sorted(vars(args).items()):
        logger.info("{}: {}".format(arg, value))

    if 'train' in args.mode:
        train_dataset, train_batch_sampler, val_dataset, val_batch_sampler = get_dataset(args)
        train_loader = DataLoader(dataset=train_dataset,
                                  batch_size=args.batch_size,
                                  num_workers=args.workers,
                                  pin_memory=True,
                                  shuffle=True,
                                  drop_last=True)
        val_loader = DataLoader(dataset=val_dataset,
                                batch_size=args.batch_size,
                                num_workers=args.workers,
                                pin_memory=True,
                                shuffle=True)

    else:
        val_dataset, val_batch_sampler = get_dataset(args, attack_root=args.results_path)
        val_loader = DataLoader(dataset=val_dataset,
                                batch_sampler=val_batch_sampler,
                                num_workers=args.workers,
                                pin_memory=True)

    BatchNorm2d = nn.SyncBatchNorm if args.distributed else nn.BatchNorm2d

    if args.mode == 'trans_test':
        model_ = args.target_model.split('_')
    elif args.mode == 'adv_attack':
        model_ = args.source_model.split('_')
    else:
        model_ = args.model.split('_')


    if 'segformer' == model_[0]:
        model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-768-768")
    elif 'mask2former' == model_[0]:
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            "facebook/mask2former-swin-small-cityscapes-semantic")
        # model = MaskFormerForInstanceSegmentation.from_pretrained("facebook/maskformer-resnet101-cityscapes")
    else:
        model = get_segmentation_model(model=model_[0], dataset=args.pretrained_data, backbone=model_[1],
        pretrained = True, root = args.pt).to(args.device)

    criterion = {"cross_entropy": nn.CrossEntropyLoss(ignore_index=255, reduction="none"), "dice_loss": DiceLoss(reduction=None)}
    # default settings for epochs, batch_size and lr
    if args.epochs is None:
        epoches = {
            'coco': 30,
            'pascal_aug': 100,
            'pascal_voc': 50,
            'pcontext': 80,
            'ade20k': 160,
            'citys': 120,
            'sbu': 160,
        }
        args.epochs = epoches[args.dataset.lower()]
    if args.lr is None:
        lrs = {
            'coco': 0.004,
            'pascal_aug': 0.001,
            'pascal_voc': 0.0001,
            'pcontext': 0.001,
            'ade20k': 0.01,
            'citys': 0.01,
            'sbu': 0.001,
        }
        args.lr = lrs[args.dataset.lower()] / 8 * args.batch_size
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params,
                                     lr=args.lr,
                                     momentum=args.momentum,
                                     weight_decay=args.weight_decay)

    # lr scheduling
    args.iters_per_epoch = len(train_dataset) // (args.num_gpus * args.batch_size)
    args.max_iters = args.epochs * args.iters_per_epoch
    lr_scheduler = WarmupPolyLR(optimizer,
                                     max_iters=args.max_iters,
                                     power=0.9,
                                     warmup_factor=args.warmup_factor,
                                     warmup_iters=args.warmup_iters,
                                     warmup_method=args.warmup_method)

    if args.distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank],
                                                         output_device=args.local_rank)

    metrics = StreamSegMetrics(val_dataset.num_class)
    actual_metrics = StreamSegMetrics(val_dataset.num_class) if args.targeted else None
    initial_metrics = StreamSegMetrics(val_dataset.num_class) if args.targeted else None



    trainer = Trainer(
        model,                    # UNet model with pretrained backbone
        model_name = args.model,
        criterion = criterion[args.loss],
        epochs=args.epochs,# number of epochs for model training
        metrics = metrics,
        actual_metrics = actual_metrics,
        initial_metrics = initial_metrics,
        logger = logger,
        args=args,
        num_classes=val_dataset.num_class,
        lr_scheduler = lr_scheduler,
        iteration=args.iterations,
        optimizer = optimizer,
        model_save_path=os.path.join(args.results_path, f"{args.attack}_{args.model}.pt")
    )

    if args.mode == 'adv_attack':
        if args.attack == 'fspgd':
            logger.info("---------- Method: {}, Source model & layer {}_{}------------".format(args.attack,args.source_model,args.source_layer))
        else:
            logger.info("---------- Method: {}, Source model-----------".format(args.attack,args.source_model))
    elif args.mode == 'trans_test':
        if args.attack == 'fspgd':
            logger.info("---------- Method: {}, Source model & layer {}_{}, Target model: {}------------".format(args.attack,args.source_model,args.source_layer, args.target_model))
        else:
            logger.info("---------- Method: {}, Source model & layer {}, Target model: {}------------".format(args.attack,args.source_model, args.target_model))
    elif args.mode == 'robust_train':
        if args.attack == 'fspgd':
            logger.info("---------- Method: {}, model & layer {}_{},------------".format(args.attack,
                                                                                      args.model,
                                                                                      args.source_layer))
        else:
            logger.info("---------- Method: {}, Source model {},------------".format(args.attack,
                                                                                             args.model))
    else:
        logger.info("---------- Original, Model {}------------".format(args.model))

    trainer.fit(train_loader, val_loader)

    # Transferability
    models = ['deeplabv3_resnet50', 'deeplabv3_resnet101', 'psp_resnet50', 'psp_resnet101', 'fcn8s_vgg16', 'segformer_mitb0', 'mask2former_swinsmall']
    args.mode = 'trans_test'
    for model_name in models:
        if args.attack == 'fspgd':
            logger.info(
                "---------- Method: {}, Source model & layer {}_{}, Target model: {}------------".format(args.attack,
                                                                                                         args.source_model,
                                                                                                         args.source_layer,
                                                                                                         args.target_model))
        else:
            logger.info(
                "---------- Method: {}, Source model & layer {}, Target model: {}------------".format(args.attack,
                                                                                                      args.source_model,
                                                                                                      args.target_model))

        if 'segformer' in model_name:
            model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-768-768")

        elif 'mask2former' in model_name:
            model = Mask2FormerForUniversalSegmentation.from_pretrained(
                "facebook/mask2former-swin-small-cityscapes-semantic")
            # model = MaskFormerForInstanceSegmentation.from_pretrained("facebook/maskformer-resnet101-cityscapes")
        else:
            model_ = model_name.split('_')
            model = get_segmentation_model(model=model_[0], dataset=args.pretrained_data, backbone=model_[1],
                                           pretrained=True, root=args.pt).to(args.device)

        trainer.trans_test(val_loader, model=model, model_name=model_name)



if __name__ == '__main__':
    ap = argparse.ArgumentParser('UNet training and evaluation script', parents=[get_args_parser()])
    args_ = ap.parse_args()
    if args_.iterations == 1:
        args_.alpha = args_.epsilon
    main(args_)
