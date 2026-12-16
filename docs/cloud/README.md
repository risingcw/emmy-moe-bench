# Device targets

The icons in this folder identify providers whose instance types are candidates for testing. No sponsorship, endorsement, credits or performance results from these providers are claimed.

| Target | Example instance | Expected device | Offline build |
| --- | --- | --- | --- |
| [Amazon EC2 G6](https://aws.amazon.com/ec2/instance-types/g6/) | `g6.4xlarge` | One L4 | `make cuda SM=89` |
| [Azure NVads A10 v5](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nvadsa10v5-series) | `Standard_NV36ads_A10_v5` | One full A10 | `make cuda SM=86` |
| [Google Compute Engine G2](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) | `g2-standard-16` | One L4 | `make cuda SM=89` |

Check the [NVIDIA compute capability table](https://developer.nvidia.com/cuda/gpus) when adding a target. The CUDA verifier uses integer counters and has no FP8 dependency. Support for this verifier does not establish model compatibility. The A10 in particular needs a separate assessment of the model's low-precision execution path.

## Existing-host check

Use `python -m emmy_moe.cloud aws` to print the proposed build and check commands. Substitute `azure`, `gcp`, `4090` or `5090` for the other targets. On the machine itself, append `--inspect` to check the model, reported memory floor and compute capability with `nvidia-smi`. The check requires one visible device in the query and reports the driver version. It cannot identify the cloud account, certify the instance type or reserve a machine.

The cloud targets are a separate portability exercise and do not enter the 648-trial consumer GPU matrix. Log the actual host memory, interconnect, driver, power settings and cost before comparing hardware. Two L4 hosts can differ in host-to-device bandwidth.

## Attribution

Icons from [Devicon v2.17.0](https://github.com/devicons/devicon/tree/v2.17.0/icons) are distributed with the [upstream license](LICENSE). Brand names and marks belong to their respective owners. The icons identify deployment targets only.
