# Sparse Training

## Accelerated sparse training

### Overview
A single training of deep learning involves tens of thousands or even millions of iterations, during which there is a large amount of redundant computation. This algorithm is based on the idea of network augmentation training and uses the parameter inheritance method to implement network augmentation algorithms at the width and depth levels to cope with different scenarios.

### Function Description

#### Accelerated sparse training of width-augmented models
#### Basic Workflow
  - After the model and optimizer are initialized, use `sparse_model_width` to wrap the model and optimizer for sparse training.

  ```py
  from msmodelslim.pytorch.sparse import sparse_model_width

model = sparse_model_width(model, optimizer, steps_per_epoch=100, epochs_each_stage=[10, 20, -1])
  ```
#### API Description
  - **sparse_model_width** provides external APIs.
  - PyTorch model after the **model** parameter is initialized.
  - PyTorch optimizer after the **optimizer** parameter is initialized.
  - Number of iterations required by a single epoch in the dataset, which is an integer. Generally, the value is the length of the dataset after being divided by batch, that is, `len(train_loader)`.
  - Number of epochs in each sparsification phase, which is a list. For example, `[10, 20, -1]` indicates that the training is divided into three phases.
    - In the first phase, the model is pruned from the original model to `1/4` of the original model, and then trained for 10 epochs.
    - In the second phase, the initial model is expanded by two times, and then trained for 20 epochs.
    - In the third phase, the value `-1` indicates that the training continues until the total number of epochs ends. The initial model is expanded to four times of the original size and then restored to the original size for training.
#### Example

  ```py
  import os
import torch
import torch_npu
import apex
from torch import nn
from apex import amp

from ascend_utils.common.utils import count_parameters
from msmodelslim.pytorch import sparse

device = torch.device("npu:{}".format(os.getenv('DEVICE_ID', 0)))
torch.npu.set_device(device)

model = nn.Sequential(
    nn.Conv2d(3, 32, 1, 1, bias=False),
    nn.Sequential(nn.Conv2d(32, 64, 1, 1, bias=False), nn.BatchNorm2d(64), nn.Conv2d(64, 32, 1, 1, bias=False)),
    nn.Sequential(nn.Conv2d(32, 64, 1, 1, bias=False), nn.BatchNorm2d(64), nn.Conv2d(64, 32, 1, 1, bias=False)),
    nn.Sequential(nn.Conv2d(32, 64, 1, 1, bias=False), nn.BatchNorm2d(64), nn.Conv2d(64, 32, 1, 1, bias=False)),
    nn.Sequential(nn.Conv2d(32, 64, 1, 1, bias=False), nn.BatchNorm2d(64), nn.Conv2d(64, 32, 1, 1, bias=False)),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(32, 10, bias=False),
).to(device)

optimizer = apex.optimizers.NpuFusedSGD(model.parameters(), lr=0.1)

steps_per_epoch, epochs_each_stage = 10, [2, 3, 1]
original_model_params = count_parameters(model)  # 10826
model, optimizer = apex.amp.initialize(model, optimizer, opt_level="O2", combine_grad=False)

# Adding the Width Sparsity Training Mode
model = sparse.sparse_model_width(
    model, optimizer, steps_per_epoch=steps_per_epoch, epochs_each_stage=epochs_each_stage
)

# Model training
for _ in range(steps_per_epoch * sum(epochs_each_stage)):
    optimizer.zero_grad()
    output = model(torch.ones([1, 3, 32, 32]).npu())
    loss = torch.mean(output)
    with amp.scale_loss(loss, optimizer) as scaled_loss:
        scaled_loss.backward()
    optimizer.step()
  ```
***

#### Accelerating sparse training of deep expansion models
#### Basic Workflow
  - After the model and optimizer are initialized, use `sparse_model_depth` to wrap the model and optimizer for sparse training.

  ```py
  from msmodelslim.pytorch.sparse import sparse_model_depth

model = sparse_model_depth(model, optimizer, steps_per_epoch=100, epochs_each_stage=[10, 20, -1])
  ```
#### API Description
  - **sparse_model_depth** provides external APIs.
  - PyTorch model after the **model** parameter is initialized
  - PyTorch optimizer after the **optimizer** parameter is initialized
  - Number of iterations required by a single epoch of the dataset, which is an integer. Generally, the value is the length of the dataset after being divided by batch, that is, `len(train_loader)`.
  - The **epochs_each_stage** parameter specifies the number of epochs in each sparsification stage. The value is a list. For example, `[10, 20, -1]` indicates that there are three stages.
    - In the first stage, the initial model is reduced to `1/4` of the original model, and 10 epochs are trained.
    - In the second stage, the initial model is expanded by two times, and 20 epochs are trained.
    - In the third stage, the number of epochs is `-1`, indicating that the training continues until the total number of epochs ends. The initial model is expanded by four times and then restored to the original size for training.
#### Example
  - `Accelerating sparse training of a model with width expansion` - In the `example`, `sparse_model_depth` is used to replace `sparse_model_width`.
***
