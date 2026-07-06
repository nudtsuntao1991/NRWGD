
import datetime
import os
import random
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard import SummaryWriter

from models import get_model
from dataset import get_dataset
from gpu_work import Worker
from config import get_config
from mcgd import MCGD, NMCGD, VRNRWGD, AdaFormRW, RWGClip
from initialize import initialize

TEST_ACCURACY = 0


def work():
    config = get_config()
    print(config)
    initialize(config, config["seed"])
    run(**config)


@torch.no_grad()
def copy_model_(src_model, dst_model):
    for p_src, p_dst in zip(src_model.parameters(), dst_model.parameters()):
        p_dst.copy_(p_src)
    for b_src, b_dst in zip(src_model.buffers(), dst_model.buffers()):
        b_dst.copy_(b_src)


@torch.no_grad()
def copy_optimizer_state_(src_opt, dst_opt):
    for src_group, dst_group in zip(src_opt.param_groups, dst_opt.param_groups):
        for src_p, dst_p in zip(src_group["params"], dst_group["params"]):
            src_state = src_opt.state.get(src_p, None)
            if src_state is None:
                dst_opt.state.pop(dst_p, None)
                continue
            if dst_p not in dst_opt.state:
                dst_opt.state[dst_p] = {}
            dst_state = dst_opt.state[dst_p]
            dst_state.clear()
            for k, v in src_state.items():
                dst_state[k] = v.clone() if torch.is_tensor(v) else v


def run(
    num_epoch,
    model_name,
    dataset_name,
    mode,
    size,
    batch_size,
    lr,
    optimizer_name,
    momentum,
    weight_decay,
    milestones,
    gamma,
    gpu,
    early_stop,
    seed,
    n_swap,
    path,
    rho=None,                    # ← 显式声明
    mcgd=False,
    nmcgd=False,
    adaform_rw=False,
    rwgclip=False,
    beta=0.999,
    eps=1e-8,
    max_grad_norm=1.0,
    **kwargs,
):
    logdir = "./runs/"
    task_name = (
        f"{model_name}_{dataset_name}/"
        f"topo-{mode}_worker-{size}_bs-{batch_size}_lr-{lr}"
        f"-lrscheduler_seed-{seed}_{optimizer_name}"
        f"_rho-{rho}"                               # ← 记录到日志目录
    )
    tb = SummaryWriter(log_dir=logdir + task_name)

    print(f"| rho | {rho}")                          # ← 启动时打印确认

    temp_train_loader, temp_test_loader, input_size, classes = get_dataset(
        rank=0,
        dataset_name=dataset_name,
        split=None,
        batch_size=batch_size,
        is_distribute=False,                         # 不分布，rho 不生效
        seed=seed,
        path=path,
        rho=rho,                                     # ← 显式传递
        **kwargs,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and gpu else "cpu")
    P = generate_P(mode, size)
    criterion = nn.CrossEntropyLoss()

    worker_list = []
    num_step = float("inf")

    print_label_dist = kwargs.get("print_label_dist", False)
    eval_interval = kwargs.get("eval_interval", 200)
    train_eval_batches = kwargs.get("train_eval_batches", 20)
    log_interval = kwargs.get("log_interval", 50)
    move_optimizer_state = kwargs.get("move_optimizer_state", True)

    vr_beta = kwargs.get("vr_beta", 0.1)

    split = [1.0 / size] * size

    for rank in range(size):
        train_loader, test_loader, input_size, classes = get_dataset(
            rank=rank,
            dataset_name=dataset_name,
            split=split,
            batch_size=batch_size,
            seed=seed,
            path=path,
            rho=rho,                                 # ← 显式传递
            **kwargs,
        )

        if print_label_dist:
            ds = train_loader.dataset
            if hasattr(ds, "targets"):
                label_counts = Counter(ds.targets)
                print(f"| Worker {rank} label distribution | {dict(label_counts)}")
            elif hasattr(ds, "labels"):
                label_counts = Counter(ds.labels)
                print(f"| Worker {rank} label distribution | {dict(label_counts)}")
            else:
                all_labels = []
                for item in train_loader:
                    all_labels.extend(item[1].tolist())
                label_counts = Counter(all_labels)
                print(f"| Worker {rank} label distribution | {dict(label_counts)}")

        torch.manual_seed(seed)
        model = get_model(model_name, input_size, classes).to(device)

        optimizer = build_optimizer(
            optimizer_name=optimizer_name,
            model=model,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            beta=beta,
            eps=eps,
            max_grad_norm=max_grad_norm,
            vr_beta=vr_beta,
        )

        schedule = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

        worker = Worker(
            rank=rank,
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            optimizer=optimizer,
            mcgd=(optimizer_name == "MCGD"),
            nmcgd=(optimizer_name in ("NMCGD", "VRNRWGD")),
            schedule=schedule,
            gpu=gpu,
        )

        worker_list.append(worker)
        num_step = min(num_step, len(train_loader))

    num_step = int(num_step)
    print(f"| num_step | {num_step}")

    total_step = 0
    selected_node = random.randint(0, size - 1)

    for epoch in range(1, num_epoch + 1):
        current_lr = worker_list[selected_node].schedule.get_last_lr()[0]
        print(f"| Epoch | {epoch}   Learning_rate: {current_lr:.6f}")
        start = time.time()

        for step in range(num_step):
            total_step += 1

            current_worker = worker_list[selected_node]
            current_worker.update_iter()
            current_worker.step()

            next_node = torch.multinomial(P[selected_node], 1).item()
            next_worker = worker_list[next_node]

            if next_node != selected_node:
                copy_model_(current_worker.model, next_worker.model)
                if move_optimizer_state:
                    copy_optimizer_state_(
                        current_worker.optimizer, next_worker.optimizer
                    )

            selected_node = next_node

            if eval_interval > 0 and total_step % eval_interval == 0:
                test_all(
                    worker_list[selected_node].model,
                    temp_train_loader,
                    temp_test_loader,
                    criterion,
                    None,
                    total_step,
                    tb,
                    device,
                    n_swap=n_swap,
                    train_max_batches=train_eval_batches,
                )

            if log_interval > 0 and (step + 1) % log_interval == 0:
                elapsed = time.time() - start
                print(
                    f"| Training | epoch: {epoch}|{num_epoch}, "
                    f"step: {step + 1}|{num_step}, "
                    f"time: {elapsed:.1f}s, "
                    f"selected_node: {selected_node}"
                )

            if total_step >= early_stop:
                break

        for worker in worker_list:
            worker.schedule_step()

        if total_step >= early_stop:
            break


def build_optimizer(
    optimizer_name, model, lr, momentum, weight_decay,
    beta=0.999, eps=1e-8, max_grad_norm=2.0, vr_beta=0.1,
):
    if optimizer_name == "MCGD":
        print("| Using MCGD |")
        return MCGD(model.parameters(), lr=lr, theta=momentum,
                     weight_decay=weight_decay)
    elif optimizer_name == "NMCGD":
        print("| Using NMCGD |")
        return NMCGD(model.parameters(), lr=lr, theta=momentum,
                      weight_decay=weight_decay, eps=eps)
    elif optimizer_name == "VRNRWGD":
        print(f"| Using VRNRWGD | theta={momentum}, beta={vr_beta}")
        return VRNRWGD(model.parameters(), lr=lr, theta=momentum,
                        beta=vr_beta, weight_decay=weight_decay, eps=eps)
    elif optimizer_name == "AdaFormRW":
        print("| Using AdaFormRW |")
        return AdaFormRW(model.parameters(), lr=lr, theta=momentum,
                          beta=beta, eps=eps, weight_decay=weight_decay)
    elif optimizer_name == "RWGClip":
        print("| Using RWGClip |")
        return RWGClip(model.parameters(), lr=lr, theta=momentum,
                        max_grad_norm=max_grad_norm, eps=eps,
                        weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer_name: {optimizer_name}")


def test_all(
    model, train_loader, test_loader, criterion,
    epoch, total_step, tb, device, n_swap=None, train_max_batches=20,
):
    global TEST_ACCURACY
    model.eval()

    def evaluate(loader, max_batches=None):
        total_loss, total_correct, total, step = 0.0, 0, 0, 0
        with torch.no_grad():
            for batch in loader:
                step += 1
                data = batch[0].to(device, non_blocking=True)
                target = batch[1].to(device, non_blocking=True)
                output = model(data)
                pred = output.argmax(dim=1)
                total_correct += pred.eq(target).sum().item()
                total += target.size(0)
                loss = criterion(output, target)
                total_loss += loss.item()
                if max_batches is not None and step >= max_batches:
                    break
        return total_loss / max(step, 1), total_correct / max(total, 1)

    print("| Test Training data |")
    trl, tra = evaluate(train_loader, max_batches=train_max_batches)
    tel, tea = evaluate(test_loader, max_batches=None)

    if epoch is None:
        print(f"| Training Set | total step: {total_step}, "
              f"train loss: {trl:.4f}, train acc: {tra:.4%}")
        print(f"| Testing Set | total step: {total_step}, "
              f"test loss: {tel:.4f}, test acc: {tea:.4%}")
        tb_step = total_step
    else:
        print(f"| Training Set | epoch: {epoch}, "
              f"train loss: {trl:.4f}, train acc: {tra:.4%}")
        print(f"| Testing Set | epoch: {epoch}, "
              f"test loss: {tel:.4f}, test acc: {tea:.4%}")
        tb_step = epoch

    tb.add_scalar("test loss - train loss", tel - trl, tb_step)
    tb.add_scalar("test loss", tel, tb_step)
    tb.add_scalar("train loss", trl, tb_step)
    tb.add_scalar("test acc", tea, tb_step)
    tb.add_scalar("train acc", tra, tb_step)

    if n_swap is not None:
        os.makedirs("./trained/", exist_ok=True)
        if tea > TEST_ACCURACY:
            TEST_ACCURACY = tea
            torch.save(model.state_dict(),
                        f"./trained/resnet18_tinyimagenet_{n_swap}_best.pt")
    model.train()


def generate_P(mode, size):
    result = torch.zeros((size, size), dtype=torch.float)
    if mode == "all":
        result = torch.ones((size, size), dtype=torch.float) / size
    elif mode == "single":
        for i in range(size):
            result[i, i] = 1.0
    elif mode == "ring":
        for i in range(size):
            result[i, i] = 1.0 / 3.0
            result[i, (i - 1 + size) % size] = 1.0 / 3.0
            result[i, (i + 1) % size] = 1.0 / 3.0
    elif mode == "star":
        for i in range(size):
            result[i, i] = 1.0 - 1.0 / size
            result[0, i] = 1.0 / size
            result[i, 0] = 1.0 / size
    elif mode == "meshgrid":
        assert size > 0
        i = int(np.sqrt(size))
        while size % i != 0:
            i -= 1
        shape = (i, size // i)
        nrow, ncol = shape
        print(shape, flush=True)
        topo = np.zeros((size, size), dtype=np.float32)
        for idx in range(size):
            topo[idx, idx] = 1.0
            if (idx + 1) % ncol != 0:
                topo[idx, idx + 1] = 1.0
                topo[idx + 1, idx] = 1.0
            if idx + ncol < size:
                topo[idx, idx + ncol] = 1.0
                topo[idx + ncol, idx] = 1.0
        topo_neighbor_with_self = [np.nonzero(topo[idx])[0] for idx in range(size)]
        for idx in range(size):
            for j in topo_neighbor_with_self[idx]:
                if idx != j:
                    topo[idx, j] = 1.0 / max(
                        len(topo_neighbor_with_self[idx]),
                        len(topo_neighbor_with_self[j]),
                    )
            topo[idx, idx] = 2.0 - topo[idx].sum()
        result = torch.from_numpy(topo)
    elif mode == "exponential":
        x = np.array(
            [1.0 if i & (i - 1) == 0 else 0.0 for i in range(size)],
            dtype=np.float32,
        )
        x /= x.sum()
        topo = np.empty((size, size), dtype=np.float32)
        for i in range(size):
            topo[i] = np.roll(x, i)
        result = torch.from_numpy(topo)
    else:
        raise ValueError(f"Unknown topology mode: {mode}")
    print(f"| topology | mode={mode}, size={size}, P_shape={tuple(result.shape)}",
          flush=True)
    return result


if __name__ == "__main__":
    work()
