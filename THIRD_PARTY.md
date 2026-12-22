# Third-party software and assets

The original PER code is released under the [Apache License 2.0](LICENSE).

## Included code

| Source | Use in this repository | License |
| --- | --- | --- |
| [openpi](https://github.com/Physical-Intelligence/openpi) | The modules in `policies/openpi/` and `policies/openpi_client/` include adaptations for bimanual training, role and viewpoint prediction, and evaluation. | [Apache-2.0](policies/LICENSE) |
| [Big Vision](https://github.com/google-research/big_vision) | The [SigLIP encoder](policies/openpi/models/siglip.py) retains the original Big Vision attribution. | [Apache-2.0](policies/LICENSE) |
| [TwinVLA](https://github.com/jellyho/TwinVLA) | The [TwinVLA pipeline](policies/twinvla/) uses upstream training code and requires the external model library. | [MIT](policies/twinvla/LICENSE) for the upstream code |

## External projects

- [LeRobot](https://github.com/huggingface/lerobot) provides the dataset format and loaders. The training environment pins the revision used for conversion.
- [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) provides the simulation environments and robot assets. Follow the [evaluation guide](common/USAGE.md) to configure your own installation.
- The [OpenVLA-OFT baseline](policies/oft/USAGE.md) runs with the [RoboTwin integration](https://github.com/RoboTwin-Platform/RoboTwin/tree/main/policy/openvla-oft) of [OpenVLA-OFT](https://github.com/moojink/openvla-oft).

Obtain pretrained parameters, tokenizers, demonstrations, and simulator assets separately. The respective providers' terms apply to these resources.
