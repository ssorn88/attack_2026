import sys, os
sys.path.append('implementation')
sys.path.append("..")
from model.model.losses import DiceLoss
from model.utils.trainer import Trainer
from model.utils.reproducibility import set_seed
from torch.utils.data import DataLoader
import torch.nn as nn
import argparse
import torch
from transformers import SegformerForSemanticSegmentation, Mask2FormerForUniversalSegmentation
from core.models.defense_pspnet import PSPNet_DDCAT, DeepLabV3_DDCAT, PSPNet, DeepLabV3
import torchvision
from metrics import StreamSegMetrics
import transforms
import logging


# from torchvision import transforms
from core.data.dataloader import get_segmentation_dataset
from core.utils.distributed import make_data_sampler, make_batch_data_sampler

from core.models.model_zoo import get_segmentation_model


def get_args_parser():
    """
    Parse arguments
    """

    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--epochs', default=1, type=int)
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)

    parser.add_argument('--model', type=str)
    parser.add_argument('--source_model', type=str, default='deeplabv3_resnet50_voc')
    parser.add_argument('--target_model', type=str)
    parser.add_argument('--workers', '-j', type=int, default=0,
                        metavar='N', help='dataloader threads')

    parser.add_argument('--local_rank', type=int, default=0)

    parser.add_argument('--pretrained_data', type=str, default='pascal_aug',
                        choices=['pascal_voc', 'pascal_aug', 'ade20k', 'citys', 'sbu'],
                        help='dataset name (default: pascal_voc)')
    parser.add_argument('--pt', type=str, default='./../pretrained_model',
                        help='Path of pretrained model to be adversarially attacked')
    parser.add_argument('--pretrained', type=bool, default=False, help='you can train models in https://github.com/Tramac/awesome-semantic-segmentation-pytorch')
# * Dataset parameters
    parser.add_argument('--dataset', type=str, default='pascal_voc',
                        choices=['pascal_voc', 'pascal_aug', 'ade20k', 'citys', 'sbu'],
                        help='dataset name (default: pascal_voc)')

    parser.add_argument('--data_root', default='/home/aivs/바탕화면/ES/defense_FSPGD_1/datasets/voc', type=str, help='root of dataset to train/eval on')
    parser.add_argument("--download", action='store_true', default=False, help="download datasets")
    parser.add_argument('--crop_size', default=513, type=int, help='crop_size for training')
    parser.add_argument('--crop_val', action='store_true', default=True, help='To crop  val images or not')

# * Save dir
    parser.add_argument('--save', default='results', type=str, help='directory to save models')

    # * Loss
    parser.add_argument('--loss', type=str, default='cross_entropy',
                        help='Loss Criteria')

    # * Large transposed convolution kernels, plots and FGSM attack
    parser.add_argument('-it', '--iterations', type=int, default=20,
                        help='number of iterations for adversarial attack')
    parser.add_argument('-at', '--attack', type=str, default='fspgd', choices={'fgsm', 'cospgd', 'segpgd', 'pgd', 'fspgd','rppgd','fspgd_proposed', 'ni_fgsm', 'ti_fgsm', 'di_fgsm', 'dag'},
                        help='Which adversarial attack')
    parser.add_argument('-ep', '--epsilon', type=float, default=0.03,
                        help='number of iterations for adversarial attack')
    parser.add_argument('-a', '--alpha', type=float, default=0.01,
                        help='number of iterations for adversarial attack')
    parser.add_argument('-nr', '--norm', type=str, default="inf", choices={'inf', 'two', 'one'},
                        help='lipschitz continuity bound to use')
    parser.add_argument('-tar', '--targeted', type=str, default="False", choices={'False', 'True'},
                        help='use a targeted attack or not')
    parser.add_argument('-feature_vis','--feature_vis', default=True)


    parser.add_argument('-m', '--mode', type=str, default='adv_attack', choices={'adv_attack', 'trans_test', 'test'},
                        help='What to do?')
    parser.add_argument('-source_layer', '--source_layer', type=str, default='layer3_2')
    parser.add_argument('-cosine', '--cosine', type=float, default=3)
    parser.add_argument('-lamda', '--lamda', type=str, default='1_1_')
    parser.add_argument('-part_ex','--part_ex', type=int, default=1)
    parser.add_argument('-part_in','--part_in', type=int, default=1)

    parser.add_argument('-defense_model', '--defense_model', type=str, default='none', choices={'ddcat', 'sat', 'none'})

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
    # value_scale = 255
    # mean = [0.485, 0.456, 0.406]
    # mean = [item * value_scale for item in mean]
    # std = [0.229, 0.224, 0.225]
    # std = [item * value_scale for item in std]


    data_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([.485, .456, .406] , [.229, .224, .225]),
    ])

    # data_transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean , std),
    # ])

    if 'train' in opts.mode:
        train_dataset = get_segmentation_dataset(opts.data_root,  root=opts.data_root, split='train', mode='train', transform=data_transform, crop_size=opts.crop_size)
        train_sampler = make_data_sampler(train_dataset, False, opts.distributed)
        train_batch_sampler = make_batch_data_sampler(train_sampler, images_per_batch=1)

        val_dataset = get_segmentation_dataset(opts.data_root,  root=opts.data_root,split='val', mode='val', transform=data_transform, crop_size=opts.crop_size)
        val_sampler = make_data_sampler(val_dataset, False, opts.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=1)

        return train_dataset, train_batch_sampler, val_dataset, val_batch_sampler

    elif 'trans_test' == opts.mode:
        val_dataset = get_segmentation_dataset(opts.dataset, root=opts.data_root, split='val', mode='val',  transform=data_transform, crop_size=opts.crop_size,
                                               attack_root=attack_root)
        val_sampler = make_data_sampler(val_dataset, False, opts.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=1)
        return val_dataset, val_batch_sampler

    else:
        val_dataset = get_segmentation_dataset(opts.dataset,  root=opts.data_root, split='val', mode='val',  transform=data_transform, crop_size=opts.crop_size)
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
            args.results_path = ('results/{}_{}_{}_lamda{}_cos{}_partex{}_partin{}'.
                                 format(args.attack, args.source_model, args.source_layer, args.lamda, args.cosine,args.part_ex,args.part_in))
        else:
            args.results_path = 'results/{}_{}'.format(args.attack, args.source_model)
    else:
        args.results_path = 'results/{}'.format(args.model)

    if args.defense_model == 'ddcat':
        args.results_path = args.results_path.split('/')[0] + '/ddcat_' + args.results_path.split('/')[1]
    elif args.defense_model == 'sat':
        args.results_path = args.results_path.split('/')[0] + '/sat_' + args.results_path.split('/')[1]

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

    val_dataset, val_batch_sampler = get_dataset(args, attack_root=args.results_path)
    val_loader = DataLoader(dataset=val_dataset,
                             batch_sampler=val_batch_sampler,
                             num_workers=args.workers,
                             pin_memory=True)


    if args.mode == 'trans_test':
        model_ = args.target_model.split('_')
    elif args.mode == 'adv_attack':
        model_ = args.source_model.split('_')
    elif args.mode == 'test':
        model_ = args.model.split('_')


    if 'segformer' == model_[0]:
        if args.dataset == 'cityscapes':
            model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-768-768")
        elif args.dataset == 'ade20k':
            model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    elif 'mask2former' == model_[0]:
        if args.dataset == 'cityscapes':
            model = Mask2FormerForUniversalSegmentation.from_pretrained(
                "facebook/mask2former-swin-small-cityscapes-semantic")
        # model = MaskFormerForInstanceSegmentation.from_pretrained("facebook/maskformer-resnet101-cityscapes")
        elif args.dataset == 'ade20k':
            model = Mask2FormerForUniversalSegmentation.from_pretrained(
                "facebook/mask2former-swin-small-ade-semantic")
    else:
        if args.defense_model == 'ddcat':
            if model_[0]== 'deeplabv3':
                model = DeepLabV3_DDCAT(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8, pretrained=False)
            elif model_[0]== 'pspnet':
                model = PSPNet_DDCAT(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8, pretrained=False)
            checkpoint = torch.load(
                    f'./../pretrained_model/{args.pretrained_data}/{model_[0]}/{args.defense_model}/{model_[0]}_{model_[1]}_{args.pretrained_data}.pth')
            # strip "module." prefix
            new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
            model.load_state_dict(new_state_dict, strict=True)
        elif args.defense_model == 'sat':
            if model_[0]== 'deeplabv3':
                model = DeepLabV3(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8, pretrained=False)
            elif model_[0]== 'pspnet':
                model = PSPNet(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8, pretrained=False)
            checkpoint = torch.load(
                        f'./../pretrained_model/{args.pretrained_data}/{model_[0]}/{args.defense_model}/{model_[0]}_{model_[1]}_{args.pretrained_data}.pth')
            # strip "module." prefix
            new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
            model.load_state_dict(new_state_dict, strict=True)
        else:
            print(args.pt)
            model = get_segmentation_model(model=model_[0], dataset=args.pretrained_data, backbone=model_[1],
                                           pretrained=True, root=args.pt).to(args.device)


    criterion = {"cross_entropy": nn.CrossEntropyLoss(ignore_index=255, reduction="none"), "dice_loss": DiceLoss(reduction=None)}
    metrics = StreamSegMetrics(val_dataset.num_class)
    actual_metrics = StreamSegMetrics(val_dataset.num_class) if args.targeted else None
    initial_metrics = StreamSegMetrics(val_dataset.num_class) if args.targeted else None

    trainer = Trainer(
        model,                    # UNet model with pretrained backbone
        criterion = criterion[args.loss],
        epochs=args.epochs,               # number of epochs for model training
        metrics = metrics,
        actual_metrics = actual_metrics,
        initial_metrics = initial_metrics,
        logger = logger,
        args=args,
        num_classes=val_dataset.num_class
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
    else:
        logger.info("---------- Original, Model {}------------".format(args.model))

    trainer.fit(val_loader=val_loader)

    # Transferability
    if args.dataset == 'cityscapes':
        models = ['deeplabv3_resnet50', 'deeplabv3_resnet101', 'psp_resnet50', 'psp_resnet101', 'fcn8s_vgg16', 'segformer_mitb0', 'mask2former_swinsmall']
    elif args.dataset == 'pascal_voc':
        models = [
            'psp_resnet50_rppgd',
            'deeplabv3_resnet50_nodefense', 'deeplabv3_resnet101_nodefense', 'psp_resnet50_nodefense', 'psp_resnet101_nodefense', 'fcn8s_vgg16_nodefense',
                  # 'pspnet_resnet50_sat', 'pspnet_resnet50_ddcat', 'deeplabv3_resnet50_sat', 'deeplabv3_resnet50_ddcat',
                  # 'pspnet_resnet101_sat', 'pspnet_resnet101_ddcat', 'deeplabv3_resnet101_sat', 'deeplabv3_resnet101_ddcat',
                  ]

    elif args.dataset == 'ade20k':
        models = ['segformer_mitb0', 'mask2former_swinsmall']
    args.mode = 'trans_test'
    for model_name in models:
        if args.attack == 'fspgd':
            logger.info(
                "---------- Method: {}, Source model & layer {}_{}, Target model: {}------------".format(args.attack,
                                                                                                         args.source_model,
                                                                                                         args.source_layer,
                                                                                                         model_name))
        else:
            logger.info(
                "---------- Method: {}, Source model & layer {}, Target model: {}------------".format(args.attack,
                                                                                                      args.source_model,
                                                                                                      model_name))

        if 'segformer' in model_name:
            if args.dataset == 'citys':
                model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-768-768")
            elif args.dataset == 'ade20k':
                model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
        elif 'mask2former' in model_name:
            if args.dataset == 'citys':
                model = Mask2FormerForUniversalSegmentation.from_pretrained(
                    "facebook/mask2former-swin-small-cityscapes-semantic")
            # model = MaskFormerForInstanceSegmentation.from_pretrained("facebook/maskformer-resnet101-cityscapes")
            elif args.dataset == 'ade20k':
                model = Mask2FormerForUniversalSegmentation.from_pretrained(
                    "facebook/mask2former-swin-small-ade-semantic")
        else:
            model_ = model_name.split('_')
            if model_[2] == 'ddcat':
                if model_[0] == 'deeplabv3':
                    model = DeepLabV3_DDCAT(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8,pretrained=False)
                    checkpoint = torch.load(
                        f'./../pretrained_model/{args.pretrained_data}/{model_[0]}/{model_[2]}/{model_[0]}_{model_[1]}_{args.pretrained_data}.pth')
                elif model_[0] == 'pspnet':
                    model = PSPNet_DDCAT(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8, pretrained=False)
                    checkpoint = torch.load(
                        f'./../pretrained_model/{args.pretrained_data}/{model_[0]}/{model_[2]}/{model_[0]}_{model_[1]}_{args.pretrained_data}.pth')
                new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
                model.load_state_dict(new_state_dict, strict=True)


            elif model_[2] == 'sat':
                if model_[0] == 'deeplabv3':
                    model = DeepLabV3(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8, pretrained=False)
                    checkpoint = torch.load(
                        f'./../pretrained_model/{args.pretrained_data}/{model_[0]}/{model_[2]}/{model_[0]}_{model_[1]}_{args.pretrained_data}.pth')
                elif model_[0] == 'pspnet':
                    model = PSPNet(layers=int(model_[1][6:]), classes=val_dataset.num_class, zoom_factor=8,pretrained=False)
                    checkpoint = torch.load(
                        f'./../pretrained_model/{args.pretrained_data}/{model_[0]}/{model_[2]}/{model_[0]}_{model_[1]}_{args.pretrained_data}.pth')
                new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
                model.load_state_dict(new_state_dict, strict=True)
            else:
                model = get_segmentation_model(model=model_[0], dataset=args.pretrained_data, backbone=model_[1],
                                               pretrained=True, root=args.pt).to(args.device)


        trainer.trans_test(val_loader, model=model, model_name=model_name)


if __name__ == '__main__':
    ap = argparse.ArgumentParser('UNet training and evaluation script', parents=[get_args_parser()])
    args_ = ap.parse_args()
    if args_.iterations == 1:
        args_.alpha = args_.epsilon
    main(args_)
