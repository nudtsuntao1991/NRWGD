# import torch
# import torch.nn as nn
# from torch.nn.modules.batchnorm import _BatchNorm





# class MCGD(torch.optim.Optimizer):  
#     def __init__(self, params, lr=0.1, theta=0.99, weight_decay=0.0001, **kwargs):  
#         assert theta >= 0.0, f"Invalid theta, should be non-negative: {theta}"  
        
#         defaults = dict(lr=lr, theta=theta, weight_decay=weight_decay, **kwargs)  
#         super(MCGD, self).__init__(params, defaults)  

#     @torch.no_grad()  
#     def step(self):  
#         for group in self.param_groups:  
#             lr = group['lr']  
#             theta = group['theta']  
#             weight_decay = group['weight_decay']  

#             for p in group['params']:  
#                 if p.grad is None:  
#                     continue  
                
#                 state = self.state[p]  

#                 # Initialize the moving average in the state dictionary  
#                 if 'avg' not in state:  
#                     state['avg'] = torch.zeros_like(p.grad)  
                
#                 # Update the moving average with the new update  
#                 state['avg'].mul_(theta).add_(p.grad, alpha=1.0 - theta)  

#                 # Apply weight decay (SGD style)  
#                 if weight_decay > 0:  
#                     p.data.add_(p.data, alpha=-weight_decay * lr)  # 施加权重衰减  

#                 # Finally, perform the parameter update step.  
#                 p.add_(state['avg'], alpha=-lr)  


# class NMCGD(torch.optim.Optimizer):  
#     def __init__(self, params, lr=0.1, theta=0.99, weight_decay=0.0001, **kwargs):  
#         assert theta >= 0.0, f"Invalid theta, should be non-negative: {theta}"  
        
#         defaults = dict(lr=lr, theta=theta, weight_decay=weight_decay, **kwargs)  
#         super(NMCGD, self).__init__(params, defaults)  

#     @torch.no_grad()  
#     def step(self):  
#         for group in self.param_groups:  
#             lr = group['lr']  
#             theta = group['theta']  
#             weight_decay = group['weight_decay']  

#             for p in group['params']:  
#                 if p.grad is None:  
#                     continue  
                
#                 state = self.state[p]  

#                 # Initialize the moving average in the state dictionary  
#                 if 'avg' not in state:  
#                     state['avg'] = torch.zeros_like(p.grad)  
                
#                 # Update the moving average with the new update  
#                 state['avg'].mul_(theta).add_(p.grad, alpha=1.0 - theta)  

#                 norm = state['avg'].norm(p=2)  
#                 if norm > 0:  
#                     normalized_grad = state['avg'] / (norm + 1e-8)  
#                 else:  
#                     normalized_grad = torch.zeros_like(state['avg'])  

#                 # Apply weight decay  
#                 if weight_decay > 0:  
#                     p.data.add_(p.data, alpha=-weight_decay * lr)  # 施加权重衰减  

#                 # Finally, perform the parameter update step.  
#                 p.add_(normalized_grad, alpha=-lr)  

# ### 更新后的 `VRNRWGD` 优化器代码  

# class VRNRWGD(torch.optim.Optimizer):  
#     def __init__(self, params, lr=0.1, theta=0.99, weight_decay=0.0001, **kwargs):  
#         assert 0.0 <= theta < 1.0, f"theta should be in [0,1): {theta}"  
        
#         defaults = dict(lr=lr, theta=theta, weight_decay=weight_decay, **kwargs)  
#         super(VRNRWGD, self).__init__(params, defaults)  

#     @torch.no_grad()  
#     def step(self):  
#         for group in self.param_groups:  
#             lr = group["lr"]  
#             theta = group["theta"]  
#             weight_decay = group['weight_decay']  # 获取权重衰减参数  

#             for p in group["params"]:  
#                 if p.grad is None:  
#                     continue  

#                 state = self.state[p]  

#                 # m^{t-1}  
#                 if "m" not in state:  
#                     state["m"] = torch.zeros_like(p.grad)  

#                 # 保存上一步的参数 w^{t-1}  
#                 if "prev_weight" not in state:  
#                     state["prev_weight"] = p.data.clone()  

#                 # 计算当前参数 w^t 的梯度  
#                 current_weight = p.data.clone()  # 保存当前参数  
#                 new_grad = p.grad.clone()  # 当前梯度 (w^t 的梯度)  

#                 # 恢复参数为上一步的参数 w^{t-1} 以计算前一步的梯度  
#                 p.data = state["prev_weight"]  
#                 prev_grad = p.grad.clone()  # 前一步梯度 (w^{t-1} 的梯度)  

#                 # 恢复当前参数  
#                 p.data = current_weight  

#                 # 符合算法中的 step 2:  
#                 # m^t = theta * m^{t-1} + grad_t - theta * grad_{t-1}  
#                 new_m = theta * state["m"] + new_grad - theta * prev_grad  

#                 # 归一化  
#                 norm = new_m.norm(p=2)  
#                 if norm > 0:  
#                     normalized_m = new_m / (norm + 1e-8)  
#                 else:  
#                     normalized_m = torch.zeros_like(new_m)  

#                 # Apply weight decay  
#                 if weight_decay > 0:  
#                     p.data.add_(p.data, alpha=-weight_decay * lr)  # 施加权重衰减  

#                 # 参数更新，对应 step 3  
#                 p.add_(normalized_m, alpha=-lr)  

#                 # 更新状态，用于下一次迭代  
#                 state["m"] = new_m  
#                 state["prev_weight"] = p.data.clone()  # 保存当前参数作为上一步的参数  




 


# # class AdaFormRW(torch.optim.Optimizer):
# #     """
# #     AdaForm-style Random Walk
# #     思路：
# #         1) 一阶动量:   m_t = theta * m_{t-1} + (1-theta) * g_t
# #         2) 二阶矩:     v_t = beta  * v_{t-1} + (1-beta)  * g_t^2
# #         3) 自适应方向: u_t = m_t / (sqrt(v_t) + eps)
# #         4) Random Walk: d_t = u_t / (||u_t||_2 + eps)
# #         5) 参数更新:   w_{t+1} = w_t - lr * d_t
# #     """

# #     def __init__(
# #         self,
# #         params,
# #         lr=0.1,
# #         theta=0.9,
# #         beta=0.999,
# #         eps=1e-8,
# #         weight_decay=1e-4,
# #         **kwargs
# #     ):
# #         assert 0.0 <= theta < 1.0, f"theta should be in [0,1): {theta}"
# #         assert 0.0 <= beta < 1.0, f"beta should be in [0,1): {beta}"
# #         assert eps > 0.0, f"eps should be positive: {eps}"

# #         defaults = dict(
# #             lr=lr,
# #             theta=theta,
# #             beta=beta,
# #             eps=eps,
# #             weight_decay=weight_decay,
# #             **kwargs
# #         )
# #         super(AdaFormRW, self).__init__(params, defaults)

# #     @torch.no_grad()
# #     def step(self):
# #         for group in self.param_groups:
# #             lr = group["lr"]
# #             theta = group["theta"]
# #             beta = group["beta"]
# #             eps = group["eps"]
# #             weight_decay = group["weight_decay"]

# #             for p in group["params"]:
# #                 if p.grad is None:
# #                     continue

# #                 grad = p.grad
# #                 state = self.state[p]

# #                 # 初始化一阶矩和二阶矩
# #                 if "m" not in state:
# #                     state["m"] = torch.zeros_like(p)
# #                 if "v" not in state:
# #                     state["v"] = torch.zeros_like(p)

# #                 # m_t = theta * m_{t-1} + (1-theta) * g_t
# #                 state["m"].mul_(theta).add_(grad, alpha=1.0 - theta)

# #                 # v_t = beta * v_{t-1} + (1-beta) * (g_t ⊙ g_t)
# #                 state["v"].mul_(beta).addcmul_(grad, grad, value=1.0 - beta)

# #                 # 自适应预条件方向
# #                 adaptive_direction = state["m"] / (state["v"].sqrt() + eps)

# #                 # Random Walk 归一化
# #                 norm = adaptive_direction.norm(p=2)
# #                 if norm > 0:
# #                     normalized_direction = adaptive_direction / (norm + eps)
# #                 else:
# #                     normalized_direction = torch.zeros_like(adaptive_direction)

# #                 # decoupled weight decay
# #                 if weight_decay > 0:
# #                     p.add_(p, alpha=-weight_decay * lr)

# #                 # 参数更新
# #                 p.add_(normalized_direction, alpha=-lr)


# # class RWGClip(torch.optim.Optimizer):
# #     """
# #     Random Walk with Gradient Clipping
# #     思路：
# #         1) 先对当前梯度做 clipping
# #         2) 再做动量平均
# #         3) 最后做 random-walk 归一化更新

# #     这里实现的是“按每个参数张量分别做 L2 norm clipping”。
# #     """

# #     def __init__(
# #         self,
# #         params,
# #         lr=0.1,
# #         theta=0.99,
# #         max_grad_norm=1.0,
# #         eps=1e-8,
# #         weight_decay=1e-4,
# #         **kwargs
# #     ):
# #         assert 0.0 <= theta < 1.0, f"theta should be in [0,1): {theta}"
# #         assert max_grad_norm > 0.0, f"max_grad_norm should be positive: {max_grad_norm}"
# #         assert eps > 0.0, f"eps should be positive: {eps}"

# #         defaults = dict(
# #             lr=lr,
# #             theta=theta,
# #             max_grad_norm=max_grad_norm,
# #             eps=eps,
# #             weight_decay=weight_decay,
# #             **kwargs
# #         )
# #         super(RWGClip, self).__init__(params, defaults)

# #     @torch.no_grad()
# #     def step(self):
# #         for group in self.param_groups:
# #             lr = group["lr"]
# #             theta = group["theta"]
# #             max_grad_norm = group["max_grad_norm"]
# #             eps = group["eps"]
# #             weight_decay = group["weight_decay"]

# #             for p in group["params"]:
# #                 if p.grad is None:
# #                     continue

# #                 grad = p.grad
# #                 state = self.state[p]

# #                 # 初始化滑动平均
# #                 if "avg" not in state:
# #                     state["avg"] = torch.zeros_like(p)

# #                 # -------- Gradient Clipping --------
# #                 grad_norm = grad.norm(p=2)
# #                 if grad_norm > max_grad_norm:
# #                     clipped_grad = grad * (max_grad_norm / (grad_norm + eps))
# #                 else:
# #                     clipped_grad = grad

# #                 # avg_t = theta * avg_{t-1} + (1-theta) * clipped_grad
# #                 state["avg"].mul_(theta).add_(clipped_grad, alpha=1.0 - theta)

# #                 # Random Walk 归一化
# #                 avg_norm = state["avg"].norm(p=2)
# #                 if avg_norm > 0:
# #                     normalized_direction = state["avg"] / (avg_norm + eps)
# #                 else:
# #                     normalized_direction = torch.zeros_like(state["avg"])

# #                 # decoupled weight decay
# #                 if weight_decay > 0:
# #                     p.add_(p, alpha=-weight_decay * lr)

# #                 # 参数更新
# #                 p.add_(normalized_direction, alpha=-lr)




# import torch


# class MCGD(torch.optim.Optimizer):
#     def __init__(self, params, lr=0.1, theta=0.99, weight_decay=0.0001, **kwargs):
#         assert 0.0 <= theta < 1.0
#         defaults = dict(lr=lr, theta=theta, weight_decay=weight_decay, **kwargs)
#         super(MCGD, self).__init__(params, defaults)

#     @torch.no_grad()
#     def step(self, closure=None):
#         loss = None
#         if closure is not None:
#             with torch.enable_grad():
#                 loss = closure()
#         for group in self.param_groups:
#             lr, theta, wd = group['lr'], group['theta'], group['weight_decay']
#             for p in group['params']:
#                 if p.grad is None:
#                     continue
#                 state = self.state[p]
#                 if 'avg' not in state:
#                     state['avg'] = torch.zeros_like(p)
#                 state['avg'].mul_(theta).add_(p.grad, alpha=1.0 - theta)
#                 if wd > 0:
#                     p.mul_(1.0 - wd * lr)
#                 p.add_(state['avg'], alpha=-lr)
#         return loss


# class NMCGD(torch.optim.Optimizer):
#     def __init__(self, params, lr=0.1, theta=0.99, weight_decay=0.0001,
#                  eps=1e-8, **kwargs):
#         assert 0.0 <= theta < 1.0
#         defaults = dict(lr=lr, theta=theta, weight_decay=weight_decay,
#                         eps=eps, **kwargs)
#         super(NMCGD, self).__init__(params, defaults)

#     @torch.no_grad()
#     def step(self, closure=None):
#         loss = None
#         if closure is not None:
#             with torch.enable_grad():
#                 loss = closure()
#         for group in self.param_groups:
#             lr    = group['lr']
#             theta = group['theta']
#             wd    = group['weight_decay']
#             eps   = group['eps']
#             for p in group['params']:
#                 if p.grad is None:
#                     continue
#                 state = self.state[p]
#                 if 'avg' not in state:
#                     state['avg'] = torch.zeros_like(p)
#                 state['avg'].mul_(theta).add_(p.grad, alpha=1.0 - theta)
#                 if wd > 0:
#                     p.mul_(1.0 - wd * lr)
#                 norm = state['avg'].norm(p=2)
#                 if norm > 0:
#                     p.add_(state['avg'], alpha=-lr / (norm + eps))
#         return loss


# class VRNRWGD(torch.optim.Optimizer):
#     r"""
#     Variance Reduced Normalized Random Walk Gradient Descent (STORM-like)

#     m^t = theta * m^{t-1} + (1-theta) * g_t + beta * (g_t - g_{t-1})
#     w^{t+1} = (1 - lr*wd) * w^t - lr * m^t / ||m^t||

#     beta=0 退化为 NMCGD。单次前向, 不需要 closure。
#     """

#     def __init__(self, params, lr=0.01, theta=0.99, beta=0.01,
#                  weight_decay=0.0001, eps=1e-8, **kwargs):
#         assert 0.0 <= theta < 1.0
#         assert beta >= 0.0
#         defaults = dict(lr=lr, theta=theta, beta=beta,
#                         weight_decay=weight_decay, eps=eps, **kwargs)
#         super(VRNRWGD, self).__init__(params, defaults)

#     @torch.no_grad()
#     def step(self, closure=None):
#         loss = None
#         if closure is not None:
#             with torch.enable_grad():
#                 loss = closure()
#         for group in self.param_groups:
#             lr    = group['lr']
#             theta = group['theta']
#             beta  = group['beta']
#             wd    = group['weight_decay']
#             eps   = group['eps']
#             for p in group['params']:
#                 if p.grad is None:
#                     continue
#                 grad = p.grad
#                 state = self.state[p]
#                 if 'm' not in state:
#                     state['m'] = grad.clone().mul_(1.0 - theta)
#                     state['prev_grad'] = grad.clone()
#                 else:
#                     diff = grad - state['prev_grad']
#                     state['m'].mul_(theta).add_(grad, alpha=1.0 - theta).add_(diff, alpha=beta)
#                     state['prev_grad'].copy_(grad)
#                 if wd > 0:
#                     p.mul_(1.0 - wd * lr)
#                 norm = state['m'].norm()
#                 if norm > 0:
#                     p.add_(state['m'], alpha=-lr / (norm + eps))
#         return loss


# class AdaFormRW(torch.optim.Optimizer):
#     def __init__(self, params, lr=0.01, theta=0.9, beta=0.999,
#                  eps=1e-8, norm_eps=1e-12, weight_decay=1e-4, **kwargs):
#         assert 0.0 <= theta < 1.0
#         assert 0.0 <= beta < 1.0
#         defaults = dict(lr=lr, theta=theta, beta=beta, eps=eps,
#                         norm_eps=norm_eps, weight_decay=weight_decay, **kwargs)
#         super(AdaFormRW, self).__init__(params, defaults)

#     @torch.no_grad()
#     def step(self, closure=None):
#         loss = None
#         if closure is not None:
#             with torch.enable_grad():
#                 loss = closure()

#         for group in self.param_groups:
#             lr       = group["lr"]
#             theta    = group["theta"]
#             beta     = group["beta"]
#             eps      = group["eps"]
#             norm_eps = group["norm_eps"]
#             wd       = group["weight_decay"]

#             for p in group["params"]:
#                 if p.grad is None:
#                     continue

#                 grad  = p.grad
#                 state = self.state[p]

#                 if "step" not in state:
#                     state["step"] = 0
#                     state["m"] = torch.zeros_like(p)
#                     state["v"] = torch.zeros_like(p)

#                 state["step"] += 1
#                 state["m"].mul_(theta).add_(grad, alpha=1.0 - theta)
#                 state["v"].mul_(beta).addcmul_(grad, grad, value=1.0 - beta)

#                 ad = state["m"] / (state["v"].sqrt() + eps)

#                 norm = ad.norm(p=2)
#                 if norm > 0:
#                     nd = ad / (norm + norm_eps)
#                 else:
#                     nd = torch.zeros_like(ad)

#                 if wd > 0:
#                     p.mul_(1.0 - wd * lr)

#                 p.add_(nd, alpha=-lr)

#         return loss


# class RWGClip(torch.optim.Optimizer):
#     def __init__(self, params, lr=0.1, theta=0.99, max_grad_norm=1.0,
#                  eps=1e-8, weight_decay=1e-4, **kwargs):
#         assert 0.0 <= theta < 1.0
#         assert max_grad_norm > 0.0
#         defaults = dict(lr=lr, theta=theta, max_grad_norm=max_grad_norm,
#                         eps=eps, weight_decay=weight_decay, **kwargs)
#         super(RWGClip, self).__init__(params, defaults)

#     @torch.no_grad()
#     def step(self, closure=None):
#         loss = None
#         if closure is not None:
#             with torch.enable_grad():
#                 loss = closure()
#         for group in self.param_groups:
#             lr    = group["lr"]
#             theta = group["theta"]
#             mgn   = group["max_grad_norm"]
#             eps   = group["eps"]
#             wd    = group["weight_decay"]
#             for p in group["params"]:
#                 if p.grad is None:
#                     continue
#                 grad  = p.grad
#                 state = self.state[p]
#                 if "avg" not in state:
#                     state["avg"] = torch.zeros_like(p)
#                 gn = grad.norm(p=2)
#                 if gn > mgn:
#                     cg = grad * (mgn / (gn + eps))
#                 else:
#                     cg = grad
#                 state["avg"].mul_(theta).add_(cg, alpha=1.0 - theta)
#                 if wd > 0:
#                     p.mul_(1.0 - wd * lr)
#                 an = state["avg"].norm(p=2)
#                 if an > 0:
#                     p.add_(state["avg"], alpha=-lr / (an + eps))
#         return loss


import torch


class MCGD(torch.optim.Optimizer):
    def __init__(self, params, lr=0.1, theta=0.99, weight_decay=0.0001, **kwargs):
        assert 0.0 <= theta < 1.0
        defaults = dict(lr=lr, theta=theta, weight_decay=weight_decay, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, theta, wd = group['lr'], group['theta'], group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if 'avg' not in state:
                    state['avg'] = torch.zeros_like(p)
                state['avg'].mul_(theta).add_(p.grad, alpha=1.0 - theta)
                if wd > 0:
                    p.mul_(1.0 - wd * lr)
                p.add_(state['avg'], alpha=-lr)
        return loss


def _gc(grad):
    """梯度中心化：对 dim>=2 的权重减去列均值"""
    if grad.dim() > 1:
        return grad - grad.mean(dim=tuple(range(1, grad.dim())), keepdim=True)
    return grad


class NMCGD(torch.optim.Optimizer):
    def __init__(self, params, lr=0.1, theta=0.99, weight_decay=0.0001,
                 eps=1e-8, gc=True, **kwargs):
        assert 0.0 <= theta < 1.0
        defaults = dict(lr=lr, theta=theta, weight_decay=weight_decay,
                        eps=eps, gc=gc, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, theta, wd, eps, gc = (group['lr'], group['theta'],
                group['weight_decay'], group['eps'], group['gc'])
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = _gc(p.grad) if gc else p.grad        # ← 唯一新增
                state = self.state[p]
                if 'avg' not in state:
                    state['avg'] = torch.zeros_like(p)
                state['avg'].mul_(theta).add_(grad, alpha=1.0 - theta)
                if wd > 0:
                    p.mul_(1.0 - wd * lr)
                norm = state['avg'].norm(p=2)
                if norm > 0:
                    p.add_(state['avg'], alpha=-lr / (norm + eps))
        return loss


class VRNRWGD(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01, theta=0.99, beta=0.1,
                 weight_decay=1e-4, eps=1e-8, gc=True, **kwargs):
        assert 0.0 <= theta < 1.0
        assert beta >= 0.0
        defaults = dict(lr=lr, theta=theta, beta=beta,
                        weight_decay=weight_decay, eps=eps, gc=gc, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, theta, beta, wd, eps, gc = (group['lr'], group['theta'],
                group['beta'], group['weight_decay'], group['eps'], group['gc'])
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = _gc(p.grad) if gc else p.grad        # ← 唯一新增
                state = self.state[p]
                if 'm' not in state:
                    state['m'] = grad.clone().mul_(1.0 - theta)
                    state['prev_grad'] = grad.clone()
                else:
                    diff = grad - state['prev_grad']
                    state['m'].mul_(theta).add_(grad, alpha=1.0 - theta).add_(diff, alpha=beta)
                    state['prev_grad'].copy_(grad)
                if wd > 0:
                    p.mul_(1.0 - wd * lr)
                norm = state['m'].norm(p=2)
                if norm > 0:
                    p.add_(state['m'], alpha=-lr / (norm + eps))
        return loss


class AdaFormRW(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01, theta=0.9, beta=0.999,
                 eps=1e-8, norm_eps=1e-12, weight_decay=1e-4, **kwargs):
        assert 0.0 <= theta < 1.0
        assert 0.0 <= beta < 1.0
        defaults = dict(lr=lr, theta=theta, beta=beta, eps=eps,
                        norm_eps=norm_eps, weight_decay=weight_decay, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, theta, beta = group['lr'], group['theta'], group['beta']
            eps, norm_eps, wd = group['eps'], group['norm_eps'], group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if 'step' not in state:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p)
                    state['v'] = torch.zeros_like(p)
                state['step'] += 1
                state['m'].mul_(theta).add_(grad, alpha=1.0 - theta)
                state['v'].mul_(beta).addcmul_(grad, grad, value=1.0 - beta)
                ad = state['m'] / (state['v'].sqrt() + eps)
                norm = ad.norm(p=2)
                if norm > 0:
                    nd = ad / (norm + norm_eps)
                else:
                    nd = torch.zeros_like(ad)
                if wd > 0:
                    p.mul_(1.0 - wd * 0.01)
                p.add_(nd, alpha=-lr)
        return loss


class RWGClip(torch.optim.Optimizer):
    def __init__(self, params, lr=0.1, theta=0.99, max_grad_norm=1.0,
                 eps=1e-8, weight_decay=1e-4, **kwargs):
        assert 0.0 <= theta < 1.0
        assert max_grad_norm > 0.0
        defaults = dict(lr=lr, theta=theta, max_grad_norm=max_grad_norm,
                        eps=eps, weight_decay=weight_decay, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, theta, mgn = group['lr'], group['theta'], group['max_grad_norm']
            eps, wd = group['eps'], group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if 'avg' not in state:
                    state['avg'] = torch.zeros_like(p)
                gn = grad.norm(p=2)
                cg = grad * (mgn / (gn + eps)) if gn > mgn else grad
                state['avg'].mul_(theta).add_(cg, alpha=1.0 - theta)
                if wd > 0:
                    p.mul_(1.0 - wd * lr)
                an = state['avg'].norm(p=2)
                if an > 0:
                    p.add_(state['avg'], alpha=-lr / (an + eps))
        return loss
