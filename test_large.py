import torch
import sys
import os
#sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)),".."))
sys.path.append("/home/abarth/src/demo-github-action")

import model
import train
from train import loss_function_DINCAE, loss_function_MSE, NetCDFLoader

import urllib
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

def setup():
    # torchrun sets RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup():
    dist.destroy_process_group()


filename = "cmems_obs-sst_glo_phy_my_l3s_P1D-m_multi-vars_9.15W-41.95E_30.05N-55.55N_1982-01-01-2022-12-31.nc"
train_indices = range(0,14975-365)
train_indices = range(14975-6*365,(14975-365-1))

test_indices = range((14975-365),14975)
nepochs = 1
nepochs = 10
varname = "adjusted_sea_surface_temperature"
npast = 7
learning_rate = 5e-4

local_rank = setup()
device = torch.device('cuda',local_rank)
rank = dist.get_rank()
world_size = dist.get_world_size()
print("world_size ",world_size)
dataset_train = train.NetCDFLoader(filename,varname,torch.device('cpu'),npast,train_indices)
sampler_train = DistributedSampler(dataset_train, shuffle=True)

# Instantiate the model
unet_model = model.UNet(2*npast,2)
unet_model_raw = unet_model.to(device)
unet_model = torch.compile(unet_model_raw)
unet_model = DDP(unet_model, device_ids=[local_rank])


train_loss_function = loss_function_DINCAE
#train_loss_function = loss_function_MSE

unet_model,losses = train.train(unet_model,dataset_train,sampler_train,nepochs,
            train_loss_function = train_loss_function,
            npast = 7,
            device = device,
            batchsize = 8,
            learning_rate = learning_rate)

model_name = f"model-{train_indices[0]}-{train_indices[-1]}-{train_loss_function.__name__}-{nepochs}.chpt"

torch.save(unet_model_raw, model_name)


# training time (seconds) 4586.4115109443665 dincae loss function 100 epochs
