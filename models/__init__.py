


from .resnet import ResNet18
from .vgg import vgg11_bn
from .deit_tiny import deit_tiny
from .hybrid_vit_cifar import hybrid_vit_cifar_small, hybrid_vit_cifar_fit


def get_model(model_name, input_size, classes):
    if model_name == "ResNet18":
        return ResNet18(input_size[0], classes)
    elif model_name == "VGG11BN":
        return vgg11_bn(input_size[0], classes)
    elif model_name == "MobileNetV3Small":
        return mobilenet_v3_small(input_size[0], classes)
    elif model_name == "DeiTTiny":
        return deit_tiny(input_size[0], classes)
    elif model_name == "HybridViTCIFARSmall":
        return hybrid_vit_cifar_small(input_size[0], classes)
    elif model_name == "HybridViTCIFARFit":
        return hybrid_vit_cifar_fit(input_size[0], classes)
