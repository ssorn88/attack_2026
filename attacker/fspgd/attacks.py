import torch
import math
import torch.nn.functional as F
from torch.func import jvp

class Attack:
    def __init__(self):
        pass

    @staticmethod
    def step_inf(
            perturbed_image,
            epsilon,
            data_grad,
            orig_image,
            alpha,
            clamp_min=0,
            clamp_max=1,
            grad_scale=None
    ):
        sign_data_grad = alpha * data_grad.sign()
        if grad_scale is not None:
            sign_data_grad *= grad_scale
        perturbed_image = perturbed_image.detach() + sign_data_grad
        delta = perturbed_image - orig_image
        delta = torch.permute(delta, (0, 2, 3, 1))
        delta = torch.clamp(delta, min=-torch.tensor(epsilon).to(orig_image.device),
                            max=torch.tensor(epsilon).to(orig_image.device))
        delta = torch.permute(delta, (0, 3, 1, 2))

        perturbed_image = orig_image + delta
        perturbed_image = torch.permute(perturbed_image, (0, 2, 3, 1))
        perturbed_image = torch.clamp(perturbed_image, torch.tensor(clamp_min).to(orig_image.device),
                                      torch.tensor(clamp_max).to(orig_image.device)).detach()
        perturbed_image = torch.permute(perturbed_image, (0, 3, 1, 2))

        return perturbed_image


    @staticmethod
    def step_l2(
            perturbed_image,
            epsilon,
            data_grad,
            orig_image,
            alpha,
            clamp_min = 0,
            clamp_max = 1,
            grad_scale = None
        ):

        data_grad = Attack.lp_normalize(
            data_grad,
            p = 2,
            epsilon = 1.0,
            decrease_only = False
        )
        if grad_scale is not None:
            data_grad *= grad_scale
        # Create the perturbed image by adjusting each pixel of the input image
        perturbed_image = perturbed_image.detach() + alpha*data_grad
        # clip to l2 ball
        delta = Attack.lp_normalize(
            noise = perturbed_image - orig_image,
            p = 2,
            epsilon = epsilon,
            decrease_only = True
        )
        # Adding clipping to maintain [0,1] range
        perturbed_image = torch.clamp(orig_image + delta, clamp_min, clamp_max).detach()
        return perturbed_image
    @staticmethod
    def lp_normalize(
            noise,
            p,
            epsilon = None,
            decrease_only = False
        ):
        if epsilon is None:
            epsilon = torch.tensor(1.0)
        denom = torch.norm(noise, p=p, dim=(-1, -2, -3))
        denom = torch.maximum(denom, torch.tensor(1E-12)).unsqueeze(1).unsqueeze(1).unsqueeze(1)
        if decrease_only:
            denom = torch.maximum(denom/epsilon, torch.tensor(1))
        else:
            denom = denom / epsilon
        return noise / denom
    @staticmethod
    def init_linf(
            images,
            epsilon,
            clamp_min=0,
            clamp_max=1,
        ):
        noise = torch.zeros_like(images)

        for i, eps in enumerate(epsilon):
            noise[:, i] = noise[:, i].uniform_(-eps, eps)
        images = images + noise
        images = torch.permute(images, (0, 2, 3, 1))
        images = torch.clamp(images, torch.tensor(clamp_min).to(images.device), torch.tensor(clamp_max).to(images.device))
        images = torch.permute(images, (0, 3, 1, 2))
        return images


    @staticmethod
    def init_l2(
            images,
            epsilon,
            clamp_min = 0,
            clamp_max = 1,
        ):
        noise = torch.empty_like(images).uniform_(-1, 1).to(images.device) * epsilon
        noise = Attack.lp_normalize(
            noise = noise,
            p = 2,
            epsilon = epsilon,
            decrease_only = False
        )
        images = images + noise
        images = images.clamp(clamp_min, clamp_max)
        return images

    @staticmethod
    def segpgd_scale(
            predictions,
            labels,
            loss,
            iteration,
            iterations,
            targeted=False,
        ):
        lambda_t = iteration/(2*iterations)
        output_idx = torch.argmax(predictions, dim=1)
        if targeted:
            loss = torch.sum(
                torch.where(
                    output_idx == labels,
                    lambda_t*loss,
                    (1-lambda_t)*loss
                )
            ) / (predictions.shape[-2]*predictions.shape[-1])
        else:
            loss = torch.sum(
                torch.where(
                    output_idx == labels,
                    (1-lambda_t)*loss,
                    lambda_t*loss
                )
            ) / (predictions.shape[-2]*predictions.shape[-1])
        return loss


    """
    Scaling of the pixel-wise loss as implemeted by: 
    Agnihotri, Shashank, et al. "CosPGD: a unified white-box adversarial attack for pixel-wise prediction tasks." 
    arXiv preprint arXiv:2302.02213 (2023).

    predictions: Float tensor of shape [batch size, channel, (image spatial resolution)]: Predictions made by the model
    labels: The ground truth/target labels, for semantic segmentation index tensor of the shape: [batch size, channel, (image spatial resolution)].
                                     for pixel-wise regression tasks, same shape as predictions
    loss: Float tensor: The loss between the predictions and the ground truth/target
    num_classes: int: For semantic segmentation the number of classes. None for pixel-wise regression tasks
    targeted: boolean: Targeted attack or not
    one_hot: boolean: To use one-hot encoding, SHOULD BE TRUE FOR SEMANTIC SEGMENTATION and FALSE FOR pixel-wise regression tasks
    """
    @staticmethod
    def cospgd_scale(
            predictions,
            labels,
            loss,
            num_classes=None,
            targeted=False,
            one_hot=True,
        ):
        if one_hot:
            transformed_target = torch.nn.functional.one_hot(
                torch.clamp(labels, labels.min(), num_classes-1),
                num_classes = num_classes
            ).permute(0,3,1,2)
        else:
            transformed_target = torch.nn.functional.softmax(labels, dim=1)
        cossim = torch.nn.functional.cosine_similarity(
            torch.nn.functional.softmax(predictions, dim=1),
            transformed_target,
            dim = 1
        )
        if targeted:
            cossim = 1 - cossim # if performing targeted attacks, we want to punish for dissimilarity to the target
        loss = cossim.detach() * loss

        return loss


    @staticmethod
    def fspgd_scale(
            mid_original,
            mid_adv,
            cosine,
            iteration,
            iterations,
            lamda
        ):
        # # print('original', mid_original.min(),mid_original.max())
        # lambda_t = iteration / iterations
        # n, c, h, w = mid_original.size()
        #
        # f_orig = torch.reshape(mid_original, (n, c, h * w))  # C X (H*W) reshape
        # del mid_original
        # W = torch.bmm(torch.transpose(f_orig, 1, 2), f_orig)
        # W = ((W * (torch.ones((n, h * w, h * w)) - torch.eye(h * w)).cuda()) > torch.cos(
        #     torch.tensor(math.pi / cosine))).float().cuda()
        #
        # f_adv = torch.reshape(mid_adv, (n, c, h * w))
        # f_diag = torch.nn.CosineSimilarity(dim=1, eps=1e-8)(f_orig, f_adv)
        # f_combi = ((torch.sum(W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)) / torch.count_nonzero(W)) / 2).mean()
        # # loss = - lambda_t * f_diag.mean() - (1 - lambda_t) * f_combi.mean()

        # lambda_t = iteration / iterations
        # n, c, h, w = mid_original.size()
        # hw = h * w
        #
        # # Reshape
        # f_orig = mid_original.view(n, c, hw)
        # f_adv = mid_adv.view(n, c, hw)
        # del mid_original, mid_adv
        #
        # # (1) CosineSimilarity via einsum
        # f_orig_norm = F.normalize(f_orig, dim=1, eps=1e-8)
        # f_adv_norm = F.normalize(f_adv, dim=1, eps=1e-8)
        # f_diag = torch.einsum('nci,nci->ni', f_orig_norm, f_adv_norm).mean()
        #
        # # (2) Compute W using cosine threshold
        # sim_matrix = torch.einsum('nci,ncj->nij', f_orig_norm, f_orig_norm)  # shape: (n, hw, hw)
        # eye = torch.eye(hw, device=sim_matrix.device).unsqueeze(0)
        # mask = ((1 - eye) > 0).float()
        # threshold = torch.cos(torch.tensor(math.pi / cosine, device=sim_matrix.device))
        # W = ((sim_matrix * mask) > threshold).float()
        #
        # # (3) lin term with f_adv
        # sim_adv = torch.einsum('nci,ncj->nij', f_adv_norm, f_adv_norm)
        # masked_sim = W * sim_adv
        # f_combi = (torch.sum(masked_sim, dim=(1, 2)) / torch.count_nonzero(W, dim=(1, 2)).float() / 2).mean()
        lambda_t = iteration / iterations
        n, c, h, w = mid_original.size()
        hw = h * w

        f_orig = F.normalize(mid_original.view(n, c, hw), dim=1, eps=1e-8)
        f_adv = F.normalize(mid_adv.view(n, c, hw), dim=1, eps=1e-8)
        del mid_original, mid_adv

        # (1) Diagonal similarity
        f_diag = (f_orig * f_adv).sum(dim=1).mean()

        # (2) Cosine similarity matrix
        sim_matrix = torch.bmm(f_orig.transpose(1, 2), f_orig)  # (n, hw, hw)

        # (3) Mask & threshold
        if 'eye_mat' not in locals() or eye_mat.shape[1] != hw:
            eye_mat = torch.eye(hw, device=sim_matrix.device).unsqueeze(0)
        mask = 1.0 - eye_mat
        threshold_val = math.cos(math.pi / cosine)
        W = ((sim_matrix > threshold_val) & (mask.bool())).float()
        W_sum = W.sum(dim=(1, 2))

        # (4) Similarity with f_adv
        sim_adv = torch.bmm(f_adv.transpose(1, 2), f_adv)
        f_combi = (W * sim_adv).sum(dim=(1, 2)) / (W_sum + 1e-6) / 2
        f_combi = f_combi.mean()
        if lamda == '1_1':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lex - lin
            row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)
            loss_per_pixel = (row_sum / W.sum(dim=2)).mean()
            gradient = - torch.mean(f_orig) - loss_per_pixel

        elif lamda == '1_t':
            lex =  f_diag.mean()
            lin =  f_combi
            loss = - lex - (1 - lambda_t) * lin
            row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            gradient = - torch.mean(f_orig) - (1 - lambda_t) * loss_per_pixel

        elif lamda == 't_1_t':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lambda_t * lex - (1 - lambda_t) * lin
            row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            gradient = - lambda_t * torch.mean(f_orig) - (1 - lambda_t) * loss_per_pixel

        elif lamda == '1_0.5':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lex - 0.5 * lin
            row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            gradient = - torch.mean(f_orig) - 0.5 * loss_per_pixel

        elif lamda == '1_t_t':
            lex = f_diag.mean()
            lin = f_combi
            loss = - (1 - lambda_t) * lex - lambda_t * lin
            row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            gradient = - (1 - lambda_t) * torch.mean(f_orig) - lambda_t * loss_per_pixel

        elif lamda == 'lex':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lex
            gradient = - torch.mean(f_orig)

        elif lamda == 'lin':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lin
            row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            gradient = - loss_per_pixel

        # grad_mid = torch.autograd.grad(-loss, mid_adv, retain_graph=True)[0]
        return loss.mean(), gradient, lex, lin


    @staticmethod
    def partfspgd_scale(
            mid_original,
            mid_adv,
            cosine,
            iteration,
            iterations,
            lamda,
            part_ex,
            part_in
        ):


        lambda_t = iteration / iterations
        b, c, h, w = mid_original.size()
        assert c % part_ex == 0, "C must be divisible by N"

        hw = h * w
        mid_orig_part = mid_original.view(b,part_ex, c//part_ex, hw)
        mid_adv_part = mid_adv.view(b,part_ex, c//part_ex, hw)
        # del mid_original, mid_adv

        f_orig_part = F.normalize(mid_orig_part, dim=2)
        f_adv_part = F.normalize(mid_adv_part, dim=2)
        del mid_orig_part, mid_adv_part

        f_dot = (f_orig_part * f_adv_part).sum(dim=2)
        f_diag = f_dot.mean(dim=1)


        assert c % part_in == 0, "C must be divisible by N"
        mid_orig_part_in = mid_original.view(b, part_in, c // part_in, hw)
        mid_adv_part_in = mid_adv.view(b, part_in, c // part_in, hw)
        del mid_original, mid_adv

        f_orig_part_in = F.normalize(mid_orig_part_in, dim=2)
        f_adv_part_in = F.normalize(mid_adv_part_in, dim=2)
        del mid_orig_part_in, mid_adv_part_in

        # (2) Cosine similarity matrix
        sim_matrix = torch.einsum('npch,npck->nphk', f_orig_part_in, f_orig_part_in)

        # (3) Mask & threshold
        if 'eye_mat' not in locals() or eye_mat.shape[1] != hw:
            eye_mat = torch.eye(hw, device=sim_matrix.device).unsqueeze(0).unsqueeze(0)
        mask = 1.0 - eye_mat
        threshold_val = math.cos(math.pi / cosine)
        W = ((sim_matrix > threshold_val) & (mask.bool())).float()
        W_num = W.sum(dim=(2, 3))

        f_adv_T_in = f_adv_part_in.transpose(2, 3)  # (n, partn, hw, group_c)
        sim_adv = torch.matmul(f_adv_T_in, f_adv_part_in)  # (n, partn, hw, hw)

        # 최종 유사도
        f_combi = (W * sim_adv).sum(dim=(2, 3)) / (W_num + 1e-6) / 2  # (n, partn)
        f_combi = f_combi.mean()
        gradient = 0
        if lamda == '1_1':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lex - lin
            # row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)
            # loss_per_pixel = (row_sum / W.sum(dim=2)).mean()
            # gradient = - torch.mean(f_orig) - loss_per_pixel

        elif lamda == '1_t':
            lex =  f_diag.mean()
            lin =  f_combi
            loss = - lex - (1 - lambda_t) * lin
            # row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            # loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            # gradient = - torch.mean(f_orig) - (1 - lambda_t) * loss_per_pixel

        elif lamda == 't_1_t':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lambda_t * lex - (1 - lambda_t) * lin
            # row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            # loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            # gradient = - lambda_t * torch.mean(f_orig) - (1 - lambda_t) * loss_per_pixel

        elif lamda == '1_0.5':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lex - 0.5 * lin
            # row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            # loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            # gradient = - torch.mean(f_orig) - 0.5 * loss_per_pixel

        elif lamda == '1_t_t':
            lex = f_diag.mean()
            lin = f_combi
            loss = - (1 - lambda_t) * lex - lambda_t * lin
            # row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            # loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            # gradient = - (1 - lambda_t) * torch.mean(f_orig) - lambda_t * loss_per_pixel

        elif lamda == 'lex':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lex
            # gradient = - torch.mean(f_orig)

        elif lamda == 'lin':
            lex = f_diag.mean()
            lin = f_combi
            loss = - lin
            # row_sum = (W * torch.bmm(torch.transpose(f_adv, 1, 2), f_adv)).sum(dim=2)  # shape: (n, hw)
            # loss_per_pixel = (row_sum /  W.sum(dim=2)).mean()  # shape: (n, hw)
            # gradient = - loss_per_pixel

        # grad_mid = torch.autograd.grad(-loss, mid_adv, retain_graph=True)[0]
        return loss.mean(), gradient, lex, lin



    def rppgd_scale(self, predictions, labels, loss, mid_adv, iteration, iterations, S, b=0.75):
        with torch.no_grad():
            current_preds = predictions.argmax(1)
            is_correct = (current_preds == labels)

            # 상태 업데이트: True(0) 상태였던 픽셀이 오답이 되면 Boundary(1)로 변경.
            # Boundary(1)나 False(2) 상태는 그대로 유지됩니다.
            S[(S == 0) & (~is_correct)] = 1

            mask_T = (S == 0).float()
            mask_B = (S == 1).float()
            mask_F = (S == 2).float()

        lambda_1 = (2 * iterations - iteration) / (2 * iterations)
        lambda_2 = (iteration - 1) / (2 * iterations)
        lambda_3 = 1 / (2 * iterations)

        loss_R = (lambda_1 * (loss * mask_T).sum() +
                  lambda_2 * (loss * mask_B).sum() +
                  lambda_3 * (loss * mask_F).sum()) / predictions.shape[0]

        loss_P = torch.tensor(0.0).to(predictions.device)

        if mask_T.sum() > 0:
            # True Region에 존재하는 클래스들의 프로토타입을 계산합니다.
            prototypes = []
            # True Region에 있는 픽셀들의 실제 레이블
            true_region_labels = labels[mask_T.bool()]
            # 그 중 고유한 클래스 레이블들
            unique_labels_in_T = torch.unique(true_region_labels)

            if len(unique_labels_in_T) > 1:
                b, c, h, w = mid_adv.shape
                # 마스크와 레이블 맵을 특징 맵의 크기로 리사이즈
                mask_T_resized = F.interpolate(mask_T.unsqueeze(1), size=(h, w), mode='nearest').squeeze(1)
                labels_resized = F.interpolate(labels.unsqueeze(1).float(), size=(h, w), mode='nearest').squeeze(
                    1).long()

                for cls in unique_labels_in_T:
                    # True Region 내 현재 클래스에 해당하는 픽셀 마스크
                    class_mask_T = (labels_resized == cls) & (mask_T_resized.bool())

                    if class_mask_T.sum() > 0:
                        # 마스크된 평균 풀링(Masked Average Pooling)으로 프로토타입 계산
                        proto = mid_adv[class_mask_T.unsqueeze(1).expand_as(mid_adv)].view(c,
                                                                                                             -1).mean(1)
                        prototypes.append(proto)

                if len(prototypes) > 1:
                    proto_tensor = torch.stack(prototypes)
                    proto_tensor = F.normalize(proto_tensor, p=2, dim=1)
                    # 프로토타입 간의 쌍별 코사인 유사도 계산
                    cosine_sim = F.cosine_similarity(proto_tensor.unsqueeze(1), proto_tensor.unsqueeze(0), dim=2)
                    # 유사도를 최대화해야 하므로, 손실은 유사도의 합으로 정의 (경사 상승법 적용)
                    loss_P = torch.triu(cosine_sim, diagonal=1).sum()

            # --- 4. 최종 손실 결합 (L_RP) ---
        loss_RP = b * loss_R + (1 - b) * loss_P

        return  loss_RP, S
        # # prediction: y^, labels: y, mid_adv: feature, iterations: t, beta: b, alpha:a, state
        # output_idx = torch.argmax(predictions, dim=1)
        # new_S = torch.where((output_idx == labels), 1, -1)
        #
        # t_mask = (S == 1)
        # b_mask = (S == 2)
        # f_mask = (S == 0)
        #
        # lambda_1 = (2 * iterations - (iteration + 1)) / (2 * iterations)
        # lambda_2 = iteration / (2 * iterations)
        # lambda_3 = 1 / (2 * iterations)
        #
        # loss_t = loss[t_mask].mean() if t_mask.sum() > 0 else torch.tensor(0.0).to(predictions.device)
        # loss_b = loss[b_mask].mean() if b_mask.sum() > 0 else torch.tensor(0.0).to(predictions.device)
        # loss_f = loss[f_mask].mean() if f_mask.sum() > 0 else torch.tensor(0.0).to(predictions.device)
        #
        # L_R = lambda_1 * loss_t + lambda_2 * loss_b + lambda_3 * loss_f
        #
        # L_P = torch.tensor(0.0).to(predictions.device)
        #
        # feat_size = mid_adv.shape[-2:]  # 특징 맵의 동적 크기 확인 (예: [28, 28])
        #
        # for j in range(predictions.shape[0]):
        #     t_mask_img = t_mask[j]
        #     if t_mask_img.sum() < 2:
        #         continue
        #
        #     labels_in_t = torch.unique(labels[j][t_mask_img])
        #     if len(labels_in_t) < 2:
        #         continue
        #
        #     prototypes = []
        #     for c in labels_in_t:
        #         # 1. 원본 크기의 마스크 생성 (예: [224, 224])
        #         class_mask_full = (labels[j] == c) & t_mask_img
        #
        #         # 2. 마스크를 특징 맵 크기로 다운샘플링 (예: [28, 28])
        #         class_mask_resized = F.interpolate(
        #             class_mask_full.unsqueeze(0).unsqueeze(0).float(),
        #             size=feat_size,
        #             mode='nearest'
        #         ).squeeze().bool()
        #
        #         if class_mask_resized.sum() == 0:
        #             continue
        #
        #         # 3. 리사이즈된 마스크로 특징 벡터 추출 및 프로토타입 계산
        #         proto = mid_adv[j].permute(1, 2, 0)[class_mask_resized].mean(dim=0)
        #         prototypes.append(proto)
        #
        #     if len(prototypes) < 2:
        #         continue
        #
        #     prototypes = torch.stack(prototypes)
        #
        #     prototypes = F.normalize(prototypes, p=2, dim=1)
        #     sim_matrix = torch.matmul(prototypes, prototypes.T)
        #
        #     loss_p_img = (sim_matrix.sum() - torch.diag(sim_matrix).sum()) / 2.0
        #     num_comb = (len(prototypes) * (len(prototypes) - 1)) / 2
        #     L_P += loss_p_img / num_comb
        #
        # L_P = L_P / predictions.shape[0]  # 배치 평균
        #
        # # 9. 최종 손실 L_RP 계산 (Algorithm 1, line 9)
        # L_RP = b * L_R + (1 - b) * L_P
        # newly_mispredicted = t_mask & (output_idx != labels)
        # S[newly_mispredicted] = 2

        return L_RP, S



    def fspgd_proposed(self, orig_images,
                       model,
                       mid_original,
                       mid_adv,
                       orig_predictions,
                       adv_predictions,
                       r=8, S=11, gamma=0.5,
                       accumulation_steps=4):

        with torch.cuda.amp.autocast():
            n_total, _, H, W = orig_images.shape
            device = orig_images.device

            try:
                pretrained = model.pretrained
                feature_extractor = torch.nn.Sequential(*list(pretrained.children())[:-2])
            except AttributeError:
                feature_extractor_layers = [
                    model.layer0, model.layer1, model.layer2, model.layer3, model.layer4
                ]
                feature_extractor = torch.nn.Sequential(*feature_extractor_layers)

            _, c, h, w = mid_original.shape
            hw = h * w

            micro_batch_size = (n_total + accumulation_steps - 1) // accumulation_steps

            # --- [수정 1] Cov 행렬을 float32로 생성하여 정밀도 확보 ---
            Cov = torch.zeros(c, c, device=device)

            for i in range(accumulation_steps):
                start_idx = i * micro_batch_size
                end_idx = min((i + 1) * micro_batch_size, n_total)

                if start_idx >= end_idx:
                    break

                primals_micro = orig_images[start_idx:end_idx]
                n_micro = primals_micro.shape[0]

                func_to_diff = lambda x: feature_extractor(x).view(n_micro * hw, c)

                for _ in range(S):
                    z_tangent = torch.randn_like(primals_micro)
                    # jvp 연산은 autocast 컨텍스트 내에서 float16으로 수행될 수 있음
                    _, Jz = jvp(func_to_diff, (primals_micro,), (z_tangent,))
                    Jz = Jz.view(n_micro, hw, c).permute(0, 2, 1)

                    cov_sample = Jz @ Jz.transpose(1, 2)
                    # Cov에 더할 때는 float32로 변환하여 정밀도 손실 방지
                    Cov += cov_sample.sum(dim=0).float() / hw

                    del z_tangent, Jz, cov_sample

            Cov /= (S * n_total)

            # --- [수정 2] 정규화(Regularization)로 수치 안정성 강화 ---
            # 작은 값의 항등 행렬(Identity Matrix)을 더해 행렬 상태를 개선
            epsilon = 1e-6
            Cov.add_(torch.eye(c, device=device) * epsilon)

            # eigh 함수에 float32 타입의 Cov를 바로 전달
            U, S, Vh = torch.linalg.svd(Cov)
            evecs = U
            # evals, evecs = torch.linalg.eigh(Cov)

            # 이후 연산을 위해 다시 half()로 변환
            U_par = evecs[:, -r:].half()
            U_par, _ = torch.linalg.qr(U_par)
            P_par = U_par @ U_par.t()
            del Cov, evecs, U_par

            # --- Loss J 계산 (이하 동일) ---
            F_x_tilde = F.normalize(mid_original.view(n_total, c, hw), dim=1, eps=1e-8)
            F_adv_tilde = F.normalize(mid_adv.view(n_total, c, hw), dim=1, eps=1e-8)
            f_x_proj = P_par @ F_x_tilde
            f_a_proj = P_par @ F_adv_tilde
            del F_x_tilde, F_adv_tilde, P_par

            p_x = F.softmax(orig_predictions.float(), dim=1)
            p_x = F.interpolate(p_x, size=(h, w), mode='bilinear', align_corners=False).view(n_total, -1, hw).squeeze(0)

            w_c = torch.sum(p_x, dim=1) + 1e-8
            mu_c_hat = (p_x @ f_x_proj.squeeze(0).transpose(0, 1)) / w_c.unsqueeze(1)
            mu_hat = (w_c.unsqueeze(0) @ mu_c_hat) / torch.sum(w_c)

            f_a_permuted = f_a_proj.squeeze(0).transpose(0, 1)
            pred_classes_orig = torch.argmax(p_x, dim=0)
            del p_x
            mu_c_hat_expanded_orig = mu_c_hat[pred_classes_orig]

            within_scatter = F.mse_loss(f_a_permuted, mu_c_hat_expanded_orig)
            between_scatter = (w_c.unsqueeze(1) * F.mse_loss(mu_c_hat, mu_hat, reduction='none')).mean()
            del w_c, mu_c_hat_expanded_orig, f_a_proj, f_x_proj # f_a_permuted는 cosine_term에 필요

            trace_ratio_term = torch.log(between_scatter) - torch.log(within_scatter + 1e-8)

            p_a = F.softmax(adv_predictions.float(), dim=1)
            p_a = F.interpolate(p_a, size=(h, w), mode='bilinear', align_corners=False).view(n_total, -1, hw).squeeze(0)

            pred_classes_adv = torch.argmax(p_a, dim=0)
            del p_a
            mu_c_hat_expanded_adv = mu_c_hat[pred_classes_adv]
            cosine_term = F.cosine_similarity(f_a_permuted, mu_c_hat_expanded_adv, dim=1).mean()

            loss_J = -trace_ratio_term - gamma * cosine_term

        return loss_J.float()


    def fspgd_pr2(self, mode, mid_orig, mid_adv, knn_k: int = None, eps: float = 1e-12 ):

        def row_l2_normalize(F_: torch.Tensor, eps: float = 1e-12):
            # F_: (N, C) -> each row to unit-norm
            norm = torch.clamp(F_.norm(dim=1, keepdim=True), min=eps)
            return F_ / norm

        def diag_inv_sqrt_from_affinity(A: torch.Tensor, eps: float = 1e-12):
            # A: (N, N) symmetric, nonneg
            deg = torch.clamp(A.sum(dim=1), min=eps)  # (N,)
            d_is = deg.rsqrt()  # (N,)
            return torch.diag(d_is)

        def frobenius_norm(M: torch.Tensor):
            return torch.sqrt(torch.sum(M * M) + 1e-12)

        def knn_sparsify(A: torch.Tensor, k: int):
            # A: (N, N) dense affinity in [0,1]
            if k is None or k >= A.size(1):
                return A
            N = A.size(0)
            vals, idx = torch.topk(A, k=k, dim=1, largest=True, sorted=False)  # (N,k)
            sparse = torch.zeros_like(A)
            sparse.scatter_(1, idx, vals)
            # symmetrize (keep max of ij/ji)
            sparse = torch.maximum(sparse, sparse.T)
            return sparse



        def segcut_paac(Fx: torch.Tensor, Fa: torch.Tensor, knn_k: int = None, eps: float = 1e-12):
            """
            PAAC loss (minimize) = -J_PAAC = + || D_a^{-1/2} S_px D_x^{-1/2} ||_F
            Fx, Fa: (N, C) clean / adv features from the same layer
            """
            N, C = Fx.shape
            Fx_bar = row_l2_normalize(Fx, eps)  # (N,C)
            Fa_bar = row_l2_normalize(Fa, eps)  # (N,C)

            # self/cross affinities (pixel×pixel), average over channels
            Ax = (Fx_bar @ Fx_bar.T) / C  # (N,N)
            Aa = (Fa_bar @ Fa_bar.T) / C  # (N,N)
            Spx = (Fa_bar @ Fx_bar.T) / C  # (N,N)

            # (옵션) sparsify for efficiency
            if knn_k is not None:
                Ax = knn_sparsify(Ax, knn_k)
                Aa = knn_sparsify(Aa, knn_k)
                Spx = knn_sparsify(Spx, knn_k)

            Dx_is = diag_inv_sqrt_from_affinity(Ax, eps)  # (N,N) diagonal
            Da_is = diag_inv_sqrt_from_affinity(Aa, eps)

            M = Da_is @ Spx @ Dx_is  # normalized cross-affinity
            loss = frobenius_norm(M)  # = || ... ||_F  (we minimize this)
            return loss

        def segcut_ssd(Fx: torch.Tensor, Fa: torch.Tensor, knn_k: int = None, eps: float = 1e-12):
            """
            SSD loss (minimize) = -J_SSD = - tr(Fa_bar^T Lx Fa_bar) / ||Fa_bar||_F^2
            Fx, Fa: (N, C)
            """
            N, C = Fx.shape
            Fx_bar = row_l2_normalize(Fx, eps)
            Fa_bar = row_l2_normalize(Fa, eps)

            Ax = (Fx_bar @ Fx_bar.T) / C  # (N,N)
            if knn_k is not None:
                Ax = knn_sparsify(Ax, knn_k)

            Dx_is = diag_inv_sqrt_from_affinity(Ax, eps)
            # normalized Laplacian L = I - D^{-1/2} A D^{-1/2}
            B = Dx_is @ Ax @ Dx_is
            Lx = torch.eye(N, device=Fx.device, dtype=Fx.dtype) - B

            # tr(Fa_bar^T Lx Fa_bar) = sum(Fa_bar * (Lx @ Fa_bar))
            LFa = Lx @ Fa_bar  # (N,C)
            num = torch.sum(Fa_bar * LFa)
            den = torch.sum(Fa_bar * Fa_bar) + eps
            j_ssd = num / den  # maximize this
            loss = j_ssd  # minimize
            return loss

        def segcut_jsim_star(Fx: torch.Tensor, Fa: torch.Tensor, eps: float = 1e-12):
            """
            J_sim* loss (minimize) = -J = + sum_p w_p * c_p
            where c_p = <F_a_bar(p), F_x_bar(p)>, w_p proportional to [c_p]_+
            """
            Fx_bar = row_l2_normalize(Fx, eps)
            Fa_bar = row_l2_normalize(Fa, eps)
            c = torch.sum(Fa_bar * Fx_bar, dim=1)  # (N,), in [-1,1]
            pos = torch.clamp(c, min=0.0)
            w = pos / (pos.sum() + eps)  # (N,)
            loss = torch.sum(w * c)  # minimize ( = -J )
            return loss

        n,c,h,w = mid_orig.shape
        Fx = mid_orig.view(c, h*w).transpose(0,1)
        Fa = mid_adv.view(c, h*w).transpose(0,1)

        loss_paac = segcut_paac(Fx, Fa, knn_k=knn_k, eps=eps)
        loss_ssd = segcut_ssd(Fx, Fa, knn_k=knn_k, eps=eps)
        loss_sim = segcut_jsim_star(Fx, Fa, eps=eps)

        if mode == '1':
            loss = -loss_paac + loss_ssd + loss_sim
        elif mode == '2':
            loss = loss_ssd + loss_sim
        elif mode == '3':
            loss = -loss_paac + loss_sim
        elif mode == '4':
            loss = -loss_paac + loss_ssd
        elif mode == '5':
            loss = -loss_paac
        elif mode == '6':
            loss = loss_ssd
        elif mode == '7':
            loss = loss_sim

        return -loss

    def fspgd_pr3(self,mode, mid_original, mid_adv, predictions, head_from_features,
                cosine=0, iteration=0, iterations=0,lamda=0,  kappa=1.0,reduction='mean'):

            def resize_to_hw_probs(probs_or_logits, target_hw, is_logits=False):
                """
                probs_or_logits: (K, Hp, Wp)  (softmax or logits)
                return probs_hw: (K, Ht, Wt)  (각 픽셀 합=1)
                """
                n, K, Hp, Wp = probs_or_logits.shape
                Ht, Wt = target_hw

                x = probs_or_logits[0].unsqueeze(0)  # (1,K,Hp,Wp)
                if is_logits:
                    x = F.softmax(x, dim=1)  # logits -> probs

                x = F.interpolate(x, size=(Ht, Wt), mode="bilinear", align_corners=False)
                x = x.clamp_min(1e-12)
                x = x / (x.sum(dim=1, keepdim=True) + 1e-12)  # per-pixel normalize
                return x.squeeze(0)  # (K,Ht,Wt)

            def sobel_edge_mag_from_probmax(probmax_1hw):
                """
                probmax_1hw: (1,1,H,W)  (최대 확률 채널의 맵)
                return: (H,W)  (Sobel gradient magnitude)
                """
                dev, dt = probmax_1hw.device, probmax_1hw.dtype
                kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], device=dev, dtype=dt).view(1, 1, 3, 3)
                ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], device=dev, dtype=dt).view(1, 1, 3, 3)
                gx = F.conv2d(probmax_1hw, kx, padding=1)
                gy = F.conv2d(probmax_1hw, ky, padding=1)
                return (gx.square() + gy.square()).sqrt().squeeze(0).squeeze(0)  # (H,W)

            def minmax01(x, eps=1e-8):
                return (x - x.amin()) / (x.amax() - x.amin() + eps)

            # ============================================================
            # 1) Fisher-guided 마스크: 두 버전
            #    (A) collision (초경량)   (B) gradient-proxy (정밀)
            # ============================================================

            @torch.no_grad()
            def fisher_mask_collision(probs_hw, kappa=1.0):
                """
                probs_hw: (K,Hf,Wf)  (특징 해상도의 확률맵)
                return w: (Hf,Wf) in [0,1]
                """
                p = probs_hw.clamp_min(1e-12)
                # Fisher trace의 초경량 근사: s_i = 1 - sum_k p_{i,k}^2
                s = 1.0 - (p * p).sum(dim=0)  # (Hf,Wf)

                # 경계 항: probmax의 Sobel magnitude
                pmax = p.max(dim=0, keepdim=True).values  # (1,Hf,Wf)
                edge = sobel_edge_mag_from_probmax(pmax.unsqueeze(0))  # (Hf,Wf)

                # w = minmax01(s + kappa * edge)
                w = torch.log(1+ (s + kappa * edge))


                return w

            def fisher_mask_gradproxy(Fc_clean, head_from_features, kappa=1.0):
                """
                Fc_clean: (C,Hf,Wf)  (클린 이미지의 중간 특징; 그래프 연결 가능해야 함)
                head_from_features: callable, Fc -> logits_hw (K,Hf,Wf)
                return w: (Hf,Wf) in [0,1]
                """
                # Fc를 그래디언트 가능한 상태로 복제
                Fc = Fc_clean.detach().requires_grad_(True)

                # 특징 -> (특징 해상도 로짓)
                logits_hw = head_from_features(Fc)  # (K,Hf,Wf)
                log_probs = F.log_softmax(logits_hw[0], dim=0)
                probs_hw = log_probs.exp()

                # 픽셀별 현재 예측 클래스에 대한 NLL 합
                pred = probs_hw.argmax(dim=0)  # (Hf,Wf)
                K, Hf, Wf = probs_hw.shape
                logp_flat = log_probs.view(K, -1)  # (K, N)
                pred_flat = pred.view(-1)  # (N,)
                N = pred_flat.numel()
                nll = -logp_flat[pred_flat, torch.arange(N, device=pred_flat.device)]
                loss = nll.sum()

                # ∂(-log p_{i,y*}) / ∂Fc  의 제곱 노름 → s_i
                Fc.grad = None
                loss.backward(retain_graph=False)
                grad = Fc.grad  # (C,Hf,Wf)
                s = (grad * grad).sum(dim=0).detach()  # (Hf,Wf)

                # 경계 항
                pmax = probs_hw.max(dim=0, keepdim=True).values  # (1,Hf,Wf)
                edge = sobel_edge_mag_from_probmax(pmax.unsqueeze(0))  # (Hf,Wf)

                # w = minmax01(s + kappa * edge)

                w = torch.log(1+ (s + kappa * edge))

                return w


            # lambda_t = iteration / iterations
            n, c, h, w = mid_original.size()
            f_orig = F.normalize(mid_original, dim=1, eps=1e-8)
            f_adv = F.normalize(mid_adv, dim=1, eps=1e-8)
            sim_map = (f_orig * f_adv).sum(dim=0)  # (Hf,Wf), ∈[-1,1]
            del mid_original, mid_adv

            if mode == "collision":
                probs_hw = resize_to_hw_probs(predictions, (h, w), is_logits=True)
                w_mask = fisher_mask_collision(probs_hw, kappa=kappa)  # (Hf,Wf)

            elif mode == "gradproxy":
                # 특징 → 로짓(특징 해상도) 경로가 head_from_features로 제공되어야 함
                w_mask = fisher_mask_gradproxy(f_orig, head_from_features, kappa=kappa)


            weighted = w_mask * sim_map
            if reduction == "mean":
                loss = -weighted.mean()
            elif reduction == "sum":
                loss = -(weighted.sum() / (w_mask.sum() + 1e-8))

            return loss.mean()

    def fspgd_pr4(self, mode, mid_original, mid_adv, predictions, head_from_features,
                cosine=0, iteration=0, iterations=0,lamda=0,  kappa=1.0,reduction='mean', eps=1e-12):



        def resize_to_hw_probs(probs_or_logits, target_hw, is_logits=False):
            """
            probs_or_logits: (K, Hp, Wp)  (softmax or logits)
            return probs_hw: (K, Ht, Wt)  (각 픽셀 합=1)
            """
            n, K, Hp, Wp = probs_or_logits.shape
            Ht, Wt = target_hw

            x = probs_or_logits[0].unsqueeze(0)  # (1,K,Hp,Wp)
            if is_logits:
                x = F.softmax(x, dim=1)  # logits -> probs

            x = F.interpolate(x, size=(Ht, Wt), mode="bilinear", align_corners=False)
            x = x.clamp_min(1e-12)
            x = x / (x.sum(dim=1, keepdim=True) + 1e-12)  # per-pixel normalize
            return x.squeeze(0)  # (K,Ht,Wt)

        def sobel_edge_mag_from_probmax(probmax_1hw):
            """
            probmax_1hw: (1,1,H,W)  (최대 확률 채널의 맵)
            return: (H,W)  (Sobel gradient magnitude)
            """
            dev, dt = probmax_1hw.device, probmax_1hw.dtype
            kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], device=dev, dtype=dt).view(1, 1, 3, 3)
            ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], device=dev, dtype=dt).view(1, 1, 3, 3)
            gx = F.conv2d(probmax_1hw, kx, padding=1)
            gy = F.conv2d(probmax_1hw, ky, padding=1)
            return (gx.square() + gy.square()).sqrt().squeeze(0).squeeze(0)  # (H,W)

        def minmax01(x, eps=1e-8):
            return (x - x.amin()) / (x.amax() - x.amin() + eps)

        @torch.no_grad()
        def fisher_mask_collision(probs_hw, kappa=1.0):
            """
            probs_hw: (K,Hf,Wf)  (특징 해상도의 확률맵)
            return w: (Hf,Wf) in [0,1]
            """
            p = probs_hw.clamp_min(1e-12)
            # Fisher trace의 초경량 근사: s_i = 1 - sum_k p_{i,k}^2
            s = 1.0 - (p * p).sum(dim=0)  # (Hf,Wf)

            # 경계 항: probmax의 Sobel magnitude
            pmax = p.max(dim=0, keepdim=True).values  # (1,Hf,Wf)
            edge = sobel_edge_mag_from_probmax(pmax.unsqueeze(0))  # (Hf,Wf)

            # w = minmax01(s + kappa * edge)
            w = torch.log(1 + (s + kappa * edge))

            return w

        def fisher_mask_gradproxy(Fc_clean, head_from_features, kappa=1.0):
            """
            Fc_clean: (C,Hf,Wf)  (클린 이미지의 중간 특징; 그래프 연결 가능해야 함)
            head_from_features: callable, Fc -> logits_hw (K,Hf,Wf)
            return w: (Hf,Wf) in [0,1]
            """
            # Fc를 그래디언트 가능한 상태로 복제
            Fc = Fc_clean.detach().requires_grad_(True)

            # 특징 -> (특징 해상도 로짓)
            logits_hw = head_from_features(Fc)  # (K,Hf,Wf)
            log_probs = F.log_softmax(logits_hw[0], dim=0)
            probs_hw = log_probs.exp()

            # 픽셀별 현재 예측 클래스에 대한 NLL 합
            pred = probs_hw.argmax(dim=0)  # (Hf,Wf)
            K, Hf, Wf = probs_hw.shape
            logp_flat = log_probs.view(K, -1)  # (K, N)
            pred_flat = pred.view(-1)  # (N,)
            N = pred_flat.numel()
            nll = -logp_flat[pred_flat, torch.arange(N, device=pred_flat.device)]
            loss = nll.sum()

            # ∂(-log p_{i,y*}) / ∂Fc  의 제곱 노름 → s_i
            Fc.grad = None
            loss.backward(retain_graph=False)
            grad = Fc.grad  # (C,Hf,Wf)
            s = (grad * grad).sum(dim=0).detach()  # (Hf,Wf)

            # 경계 항
            pmax = probs_hw.max(dim=0, keepdim=True).values  # (1,Hf,Wf)
            edge = sobel_edge_mag_from_probmax(pmax.unsqueeze(0))  # (Hf,Wf)

            # w = minmax01(s + kappa * edge)

            w = torch.log(1 + (s + kappa * edge))

            return w

        # lambda_t = iteration / iterations
        n, c, h, w = mid_original.size()
        f_orig = F.normalize(mid_original, dim=1, eps=1e-8)
        f_adv = F.normalize(mid_adv, dim=1, eps=1e-8)
        sim_map = (f_orig * f_adv).sum(dim=0)  # (Hf,Wf), ∈[-1,1]
        del mid_original, mid_adv

        def build_Rij_from_probs(probs_or_logits_hw, *, is_logits=False, eps=1e-12, use_tanh=True):
            """
            probs_or_logits_hw: (K,H,W)   aligned to feature resolution (already resized), clean probs/logits
            return R: (N,N) with N=H*W, R_ij = 1 - 2*(p_i^T p_j) in [-1,1] (optionally tanh sharpen)
            """
            if is_logits:
                P = F.softmax(probs_or_logits_hw, dim=0)
            else:
                P = probs_or_logits_hw

            P = P.clamp_min(eps)  # (K,H,W)
            K, H, W = P.shape
            N = H * W
            P2 = P.view(K, N)  # columns are pixels: p_i in Δ^K
            same = P2.t().matmul(P2)  # (N,N): p_i^T p_j
            R = 1.0 - 2.0 * same  # (N,N) in [-1,1]
            if use_tanh:
                R = torch.tanh(R)  # optional sharpening (no extra hparams)
            return R


        if mode == "collision":
            probs_hw = resize_to_hw_probs(predictions, (h, w), is_logits=True)
            w_mask = fisher_mask_collision(probs_hw, kappa=kappa)  # (Hf,Wf)

        elif mode == "gradproxy":
            # 특징 → 로짓(특징 해상도) 경로가 head_from_features로 제공되어야 함
            w_mask = fisher_mask_gradproxy(f_orig, head_from_features, kappa=kappa)

        weighted = w_mask * sim_map
        if reduction == "mean":
            lex = -weighted.mean()
        elif reduction == "sum":
            lex = -(weighted.sum() / (w_mask.sum() + 1e-8))

        def _build_W_from_w(w: torch.Tensor) -> torch.Tensor:
            """
            w: (H,W) in [0,1]
            return W: (N,N) with W_ij = w_i * w_j, i,j are pixel indices after flatten
            """
            H, W = w.shape
            n = H * W
            v = w.reshape(n)
            return v[:, None] * v[None, :]

        def _postprocess_M(M: torch.Tensor, eps: float = 1e-12):
            """
            Symmetrize, zero diag, median-scale, split to W_same/W_diff.
            """
            M = 0.5 * (M + M.t())
            M.fill_diagonal_(0.0)
            scale = torch.median(M.abs().reshape(-1))
            M = M / (scale + eps)
            W_same = F.relu(-M)
            W_diff = F.relu(M)
            return M

        def build_M_sum_fixed(R: torch.Tensor, W: torch.Tensor, alpha: float = 0.5, eps: float = 1e-12):
            """
            R: (N,N) in [-1,1] (sign-carrying relation)
            w: (H,W) in [0,1]  (pixel importance)
            """
            s = torch.sign(R)
            A = alpha * R.abs() + (1.0 - alpha) * W
            M = s * A
            return _postprocess_M(M, eps=eps)

        # ============================================================
        # A-2) sum-auto (global auto-weight by variance)
        # alpha = Var(|R|) / ( Var(|R|) + Var(W) )
        # M_ij = sign(R_ij) * ( alpha*|R_ij| + (1-alpha)*W_ij )
        # ============================================================
        def build_M_sum_auto(R: torch.Tensor, w: torch.Tensor, eps: float = 1e-12):
            """
            R: (N,N), w: (H,W)
            """
            W = _build_W_from_w(w)
            r_abs = R.abs().reshape(-1)
            w_flat = W.reshape(-1)
            var_r = r_abs.var(unbiased=False)
            var_w = w_flat.var(unbiased=False)
            alpha = var_r / (var_r + var_w + eps)

            s = torch.sign(R)
            A = alpha * R.abs() + (1.0 - alpha) * W
            M = s * A
            return _postprocess_M(M, eps=eps)

        # ============================================================
        # A-3) sum-pair (per-pair auto-weight)
        # alpha_ij = |R_ij| / ( |R_ij| + W_ij + eps )
        # M_ij = sign(R_ij) * ( alpha_ij*|R_ij| + (1-alpha_ij)*W_ij )
        # ============================================================
        def build_M_sum_pair(R: torch.Tensor, w: torch.Tensor, eps: float = 1e-12):
            """
            R: (N,N), w: (H,W)
            """
            W = _build_W_from_w(w)
            Rabs = R.abs()
            alpha = Rabs / (Rabs + W + eps)
            s = torch.sign(R)
            A = alpha * Rabs + (1.0 - alpha) * W
            M = s * A
            return _postprocess_M(M, eps=eps)

        p_hw = resize_to_hw_probs(predictions, (h, w))
        R = build_Rij_from_probs(p_hw)

        sim_adv = f_adv.view(c,h*w).T @ f_adv.view(c,h*w)
        # lin = - (R * sim_adv)
        # lin = 0.5 * (lin + lin.t())
        # lin.fill_diagonal_(0.0)
        # scale = torch.median(lin.abs().flatten())
        # lin = lin / (scale + eps)

        lin = build_M_sum_fixed(R,sim_adv)

        loss = - lex + lin


        # grad_mid = torch.autograd.grad(-loss, mid_adv, retain_graph=True)[0]
        return loss.mean()


    @staticmethod
    def pgd_scale(
            predictions,
            labels,
            loss,
            num_classes=None,
            targeted=False,
            one_hot=True,
        ):

        loss = loss

        return loss
