import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import models.dino.vision_transformer as dino_vit


class MultiCropWrapper(nn.Module):
    """
    Minimal DINO multi-crop wrapper.

    Input:
        list of crops:
            [B, C, 224, 224], [B, C, 224, 224], [B, C, 96, 96], ...

    Output:
        concatenated DINO head logits.
    """

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()

        backbone.head = nn.Identity()

        self.backbone = backbone
        self.head = head

    def forward(self, x):
        if not isinstance(x, list):
            x = [x]

        # group crops by resolution for efficiency
        crop_sizes = [inp.shape[-1] for inp in x]
        unique_sizes = []

        for s in crop_sizes:
            if len(unique_sizes) == 0 or unique_sizes[-1] != s:
                unique_sizes.append(s)

        start_idx = 0
        outputs = []

        for size in unique_sizes:
            end_idx = start_idx

            while end_idx < len(x) and x[end_idx].shape[-1] == size:
                end_idx += 1

            batch = torch.cat(x[start_idx:end_idx], dim=0)
            out = self.backbone(batch)
            outputs.append(out)

            start_idx = end_idx

        output = torch.cat(outputs, dim=0)

        return self.head(output)


class DinoEncoderAdapter(nn.Module):
    """
    Adapter so DINO backbone can be evaluated with the same linear probe code.

    JEPA linear probe expects:
        encoder.forward_features(imgs)

    DINO backbone forward already returns CLS features, so:
        forward_features(x) = backbone(x)
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()

        self.backbone = backbone
        self.embed_dim = backbone.embed_dim

    def forward_features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.forward_features(x)


class DINOLoss(nn.Module):
    def __init__(
        self,
        out_dim,
        ncrops,
        warmup_teacher_temp,
        teacher_temp,
        warmup_teacher_temp_epochs,
        nepochs,
        student_temp=0.1,
        center_momentum=0.9,
    ):
        super().__init__()

        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.ncrops = ncrops

        self.register_buffer("center", torch.zeros(1, out_dim))

        warmup_teacher_temp_epochs = int(warmup_teacher_temp_epochs)

        self.teacher_temp_schedule = np.concatenate(
            (
                np.linspace(
                    warmup_teacher_temp,
                    teacher_temp,
                    warmup_teacher_temp_epochs,
                ),
                np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp,
            )
        )

    def forward(self, student_output, teacher_output, epoch, update_center=True):
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        temp = self.teacher_temp_schedule[epoch]

        teacher_out = F.softmax(
            (teacher_output - self.center) / temp,
            dim=-1,
        )

        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0.0
        n_loss_terms = 0

        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    continue

                loss = torch.sum(
                    -q * F.log_softmax(student_out[v], dim=-1),
                    dim=-1,
                )

                total_loss += loss.mean()
                n_loss_terms += 1

        total_loss /= n_loss_terms

        if update_center:
            self.update_center(teacher_output)

        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        batch_center = torch.mean(teacher_output, dim=0, keepdim=True)

        self.center = (
            self.center * self.center_momentum
            + batch_center * (1.0 - self.center_momentum)
        )


def init_dino_models(args, device):
    model_name = args["meta"]["model_name"]
    patch_size = args["mask"]["patch_size"]

    dino_cfg = args.get("dino", {})

    if model_name not in dino_vit.__dict__:
        raise ValueError(
            f"DINO model '{model_name}' is not defined in models.dino.vision_transformer. "
            f"Use vit_tiny, vit_small, or vit_base unless you add vit_large yourself."
        )

    student_backbone = dino_vit.__dict__[model_name](
        patch_size=patch_size,
        drop_path_rate=dino_cfg.get("drop_path_rate", 0.0),
    )

    teacher_backbone = dino_vit.__dict__[model_name](
        patch_size=patch_size,
        drop_path_rate=0.0,
    )

    embed_dim = student_backbone.embed_dim

    student = MultiCropWrapper(
        student_backbone,
        dino_vit.DINOHead(
            in_dim=embed_dim,
            out_dim=dino_cfg.get("out_dim", 65536),
            use_bn=dino_cfg.get("use_bn_in_head", False),
            norm_last_layer=dino_cfg.get("norm_last_layer", True),
            nlayers=dino_cfg.get("head_nlayers", 3),
            hidden_dim=dino_cfg.get("head_hidden_dim", 2048),
            bottleneck_dim=dino_cfg.get("head_bottleneck_dim", 256),
        ),
    )

    teacher = MultiCropWrapper(
        teacher_backbone,
        dino_vit.DINOHead(
            in_dim=embed_dim,
            out_dim=dino_cfg.get("out_dim", 65536),
            use_bn=dino_cfg.get("use_bn_in_head", False),
            norm_last_layer=False,
            nlayers=dino_cfg.get("head_nlayers", 3),
            hidden_dim=dino_cfg.get("head_hidden_dim", 2048),
            bottleneck_dim=dino_cfg.get("head_bottleneck_dim", 256),
        ),
    )

    student.to(device)
    teacher.to(device)

    teacher.load_state_dict(student.state_dict())

    for p in teacher.parameters():
        p.requires_grad = False

    return student, teacher, student_backbone, teacher_backbone