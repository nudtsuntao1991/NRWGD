

# import argparse


# def str2bool(v):
#     if isinstance(v, bool):
#         return v
#     v = str(v).lower()
#     if v in ("yes", "true", "t", "1", "y"):
#         return True
#     if v in ("no", "false", "f", "0", "n"):
#         return False
#     raise argparse.ArgumentTypeError("Boolean value expected.")


# def get_config():
#     parser = argparse.ArgumentParser()
#     # decentralized
#     parser.add_argument('-P', '--mode', help='backend, default="all"',
#                         dest='mode', type=str, default="ring")
#     parser.add_argument('-S', '--size', help='size, default=16',
#                         dest='size', type=int, default=16)

#     # old flags: keep for compatibility
#     parser.add_argument('--mcgd', help='True if you want to use the MCGD.',
#                         type=str2bool, default=False)
#     parser.add_argument('--nmcgd', help='True if you want to use the NMCGD.',
#                         type=str2bool, default=False)

#     # new flags: keep compatibility with your command line
#     parser.add_argument('--adaform_rw', help='True if you want to use the AdaFormRW.',
#                         type=str2bool, default=False)
#     parser.add_argument('--rwgclip', help='True if you want to use the RWGClip.',
#                         type=str2bool, default=False)

#     # unified optimizer name, optional
#     parser.add_argument('--optimizer_name',
#                         help='optimizer name: MCGD / NMCGD / VRNRWGD / AdaFormRW / RWGClip',
#                         dest='optimizer_name', type=str, default=None,
#                         choices=['MCGD', 'NMCGD', 'VRNRWGD', 'AdaFormRW', 'RWGClip'])

#     # model
#     parser.add_argument('-mn', '--model_name', help='model name, default=\'Linear\'',
#                         dest='model_name', type=str, default='ResNet18')
#     # dataset
#     parser.add_argument('-p', '--path', help='path of dataset, default=\'../data\'',
#                          dest='path', type=str, default='/ssd/datasets/cifar')
#     # parser.add_argument('-p', '--path', help='path of dataset, default=\'../data\'',
#     #                     dest='path', type=str, default='/ssd/datasets/imagenet/tiny-imagenet-200')
#     parser.add_argument('-dn', '--dataset_name', help='dataset_name, default=\'CIFAR\'',
#                         dest='dataset_name', type=str, default='CIFAR10')
#     parser.add_argument('-bs', '--batch_size', help='batch_size, default=32',
#                         dest='batch_size', type=int, default=64)
#     parser.add_argument('-ns', '--n_swap', help='n_swap, default=0',
#                         dest='n_swap', type=int, default=None)

#     # train
#     parser.add_argument('-ne', '--num_epoch', help='num_epoch, default=100',
#                         dest='num_epoch', type=int, default=120)
#     parser.add_argument('-lr', '--lr', help='learning_rate, default=0.01',
#                         dest='lr', type=float, default=0.01)
#     parser.add_argument('-ms', '--milestones', help='scheduler, default=[240, 480, 720]', nargs='+',
#                         dest='milestones', type=int, default=[240, 480, 720])
#     parser.add_argument('-g', '--gamma', help='gamma, default=0.2',
#                         dest='gamma', type=float, default=0.2)
#     parser.add_argument('-mm', '--momentum', help='momentum, default=0.99',
#                         dest='momentum', type=float, default=0.99)
#     parser.add_argument('-wd', '--weight_decay', help='weight_decay, default=0.0001',
#                         dest='weight_decay', type=float, default=0.0001)
#     parser.add_argument('-es', '--early_stop', help='early_stop, default=10000000',
#                         dest='early_stop', type=int, default=10000000)
#     parser.add_argument('--seed', help='seed, default=42',
#                         dest='seed', type=int, default=42)

#     # new optimizer hyperparameters
#     parser.add_argument('--beta', help='beta for AdaFormRW, default=0.999',
#                         dest='beta', type=float, default=0.999)
#     parser.add_argument('--eps', help='eps for AdaFormRW / RWGClip, default=1e-8',
#                         dest='eps', type=float, default=1e-8)
#     parser.add_argument('--max_grad_norm', help='max_grad_norm for RWGClip, default=1.0',
#                         dest='max_grad_norm', type=float, default=1.0)

#     # device
#     parser.add_argument('-G', '--gpu', help='use gpu for train default True',
#                         dest='gpu', type=str2bool, default=True)

#     args = parser.parse_args()
#     config = args.__dict__

#     # align old/new flags without changing any data-related behavior
#     if config['optimizer_name'] is None:
#         if config['mcgd']:
#             config['optimizer_name'] = 'MCGD'
#         elif config['nmcgd']:
#             config['optimizer_name'] = 'NMCGD'
#         elif config['adaform_rw']:
#             config['optimizer_name'] = 'AdaFormRW'
#         elif config['rwgclip']:
#             config['optimizer_name'] = 'RWGClip'
#         else:
#             config['optimizer_name'] = 'VRNRWGD'

#     return config




####################################################revision hete


import argparse


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def get_config():
    parser = argparse.ArgumentParser()
    # decentralized
    parser.add_argument('-P', '--mode', help='backend, default="all"',
                        dest='mode', type=str, default="ring")
    parser.add_argument('-S', '--size', help='size, default=16',
                        dest='size', type=int, default=16)

    # old flags: keep for compatibility
    parser.add_argument('--mcgd', help='True if you want to use the MCGD.',
                        type=str2bool, default=False)
    parser.add_argument('--nmcgd', help='True if you want to use the NMCGD.',
                        type=str2bool, default=False)

    # new flags: keep compatibility with your command line
    parser.add_argument('--adaform_rw', help='True if you want to use the AdaFormRW.',
                        type=str2bool, default=False)
    parser.add_argument('--rwgclip', help='True if you want to use the RWGClip.',
                        type=str2bool, default=False)

    # unified optimizer name, optional
    parser.add_argument('--optimizer_name',
                        help='optimizer name: MCGD / NMCGD / VRNRWGD / AdaFormRW / RWGClip',
                        dest='optimizer_name', type=str, default=None,
                        choices=['MCGD', 'NMCGD', 'VRNRWGD', 'AdaFormRW', 'RWGClip'])

    # model
    parser.add_argument('-mn', '--model_name', help='model name, default=\'Linear\'',
                        dest='model_name', type=str, default='ResNet18')
    # dataset
    parser.add_argument('-p', '--path', help='path of dataset, default=\'../data\'',
                         dest='path', type=str, default='/ssd/datasets/cifar')
    parser.add_argument('-dn', '--dataset_name', help='dataset_name, default=\'CIFAR\'',
                        dest='dataset_name', type=str, default='CIFAR10')
    parser.add_argument('-bs', '--batch_size', help='batch_size, default=32',
                        dest='batch_size', type=int, default=64)
    parser.add_argument('-ns', '--n_swap', help='n_swap, default=0',
                        dest='n_swap', type=int, default=None)

    # ===================== Non-IID 控制 =====================
    parser.add_argument('--rho', help='Non-IID degree: 0.0=IID, 1.0=fully Non-IID, default=0.5',
                        dest='rho', type=float, default=0.5)
    # ========================================================

    # train
    parser.add_argument('-ne', '--num_epoch', help='num_epoch, default=100',
                        dest='num_epoch', type=int, default=120)
    parser.add_argument('-lr', '--lr', help='learning_rate, default=0.01',
                        dest='lr', type=float, default=0.01)
    parser.add_argument('-ms', '--milestones', help='scheduler, default=[240, 480, 720]', nargs='+',
                        dest='milestones', type=int, default=[240, 480, 720])
    parser.add_argument('-g', '--gamma', help='gamma, default=0.2',
                        dest='gamma', type=float, default=0.2)
    parser.add_argument('-mm', '--momentum', help='momentum, default=0.99',
                        dest='momentum', type=float, default=0.99)
    parser.add_argument('-wd', '--weight_decay', help='weight_decay, default=0.00005',
                        dest='weight_decay', type=float, default=0.0001)
    parser.add_argument('-es', '--early_stop', help='early_stop, default=10000000',
                        dest='early_stop', type=int, default=10000000)
    parser.add_argument('--seed', help='seed, default=0',
                        dest='seed', type=int, default=0)

    # new optimizer hyperparameters
    parser.add_argument('--beta', help='beta for AdaFormRW, default=0.999',
                        dest='beta', type=float, default=0.999)
    parser.add_argument('--eps', help='eps for AdaFormRW / RWGClip, default=1e-8',
                        dest='eps', type=float, default=1e-8)
    parser.add_argument('--max_grad_norm', help='max_grad_norm for RWGClip, default=1.0',
                        dest='max_grad_norm', type=float, default=1.0)

    # largegradient test
    parser.add_argument("--loss_scale_alpha", type=float, default=1.0)
    parser.add_argument("--record_grad_norm", action="store_true")
    parser.add_argument("--failure_loss_threshold", type=float, default=None)
    parser.add_argument("--payload_factor", type=int, default=None)

    # device
    parser.add_argument('-G', '--gpu', help='use gpu for train default True',
                        dest='gpu', type=str2bool, default=True)

    args = parser.parse_args()
    config = args.__dict__

    # align old/new flags without changing any data-related behavior
    if config['optimizer_name'] is None:
        if config['mcgd']:
            config['optimizer_name'] = 'MCGD'
        elif config['nmcgd']:
            config['optimizer_name'] = 'NMCGD'
        elif config['adaform_rw']:
            config['optimizer_name'] = 'AdaFormRW'
        elif config['rwgclip']:
            config['optimizer_name'] = 'RWGClip'
        else:
            config['optimizer_name'] = 'VRNRWGD'

    return config
