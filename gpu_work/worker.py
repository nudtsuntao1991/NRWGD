from typing import List

import copy

from torch.utils.data import DataLoader
from torch.nn import Module
import torch.nn as nn

import torch


class Worker:
    def __init__(self, rank, model: Module,
                 train_loader: DataLoader, test_loader: DataLoader,
                 optimizer, mcgd, nmcgd, schedule,
                 gpu=True):
        self.rank = rank
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.train_loader_iter = train_loader.__iter__()
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optimizer
        self.mcgd = mcgd
        self.nmcgd = nmcgd
        self.schedule = schedule
        self.device = torch.device("cuda" if torch.cuda.is_available() and gpu else "cpu")
        self.model.to(self.device)

    def update_iter(self):
        self.train_loader_iter = self.train_loader.__iter__()

    def step(self):
        self.model.train()
        self.model.to(self.device)

        batch = self.train_loader_iter.next()
        data, target = batch[0].to(self.device), batch[1].to(self.device)

        if self.mcgd:
            # MCGD
            # first forward-backward step
            # enable_running_stats(self.model)
            output = self.model(data)
            loss = self.criterion(output, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        elif self.nmcgd:
            output = self.model(data)
            loss = self.criterion(output, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()       
        

        else:


        #  VRNRWGD
            output = self.model(data)  
            loss = self.criterion(output, target)   # attain f(w^t)  
            self.optimizer.zero_grad()  
            loss.backward()                          # attain ▽f(w^t)  
            self.optimizer.step()                    # First step of VRNRWGD  

            # 计算前一步参数 w^{t-1} 的梯度  
            # 恢复上一步的权重  
            prev_weight = self.optimizer.state[self.model.parameters()].get("prev_weight")  
            if prev_weight is not None:  
                for p in self.model.parameters():  
                    p.data = prev_weight  

            output = self.model(data)                # Recompute output for w^{t-1}  
            loss = self.criterion(output, target)    # Recompute loss  
            self.optimizer.zero_grad()  
            loss.backward()                          # attain ▽f(w^{t-1})  
            self.optimizer.step()                    # Second step of VRNRWGD  

    


            # output = self.model(data)
            # loss = self.criterion(output, target)
            # self.optimizer.zero_grad()
            # loss.backward()
            # self.optimizer.step()

    def step_csgd(self):
        self.model.train()
        self.model.to(self.device)

        batch = self.train_loader_iter.next()
        data, target = batch[0].to(self.device), batch[1].to(self.device)
        output = self.model(data)
        loss = self.criterion(output, target)
        self.optimizer.zero_grad()
        loss.backward()

        # self.model.cpu()

        grad_dict = {}
        for name, param in self.model.named_parameters():
            grad_dict[name] = param.grad.data

        return grad_dict

    def update_grad(self):
        self.optimizer.step()


    def schedule_step(self):
        self.schedule.step()
