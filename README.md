## Qwen2.5-VLA
This is a reimplementation of the Pi0 papers with a few additions ([Pi0 flow-based](https://arxiv.org/pdf/2410.24164v1), [Pi0-AR](https://arxiv.org/pdf/2501.09747)).

The implementation builds directly on Qwen2.5-VL (see `https://github.com/QwenLM/Qwen2.5-VL`). This repository is for educational purposes: you can easily clone it, set up an environment, and debug on a laptop.

The few additions from the original Pi0 and Pi0-AR 
- The model first generates text and, when done, generates the action. “Done” is signaled when the model emits `config.action_start_token_id`.
- MTP heads can be enabled.
- The AR implementation also supports an "action expert" (enable with `action_expert=True` in the config).
- The AR version uses two different tokenizers: one for text and one for actions.
- Multi-turn interaction is supported, i.e., not only `text + visual + state -> actions`, but also `text + visual + state -> actions -> visual + state -> actions`. (Not yet supported by the small test script; will be added.)

Note: This is not an exact reimplementation. There is no need for one—see existing references below:
- Original Pi0 repository (openpi) by Physical Intelligence: `https://github.com/Physical-Intelligence/openpi`
- LeRobot reimplementation in PyTorch: `https://github.com/huggingface/lerobot`

- Still needs an adapted `generate` function.

Vision-Language-Action model for robotics that processes **Text + State + Image + Actions**.

## Setup + Test

```bash
python -m venv vla_env
source vla_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
The test script to debug:
```bash
python test_vla_standalone.py
```

## Additional details

Inputs:
- **Text**: Natural-language instructions (e.g., "pick up the red cube")
- **State**: Physical state vector
- **Image**: Visual observations from robot cameras

Outputs:
- **Text**: Chain-of-thought before the actions themselves
- **Actions**: Discrete tokens or continuous vectors

The two operation modes:
- [Autoregressive (AR)](https://arxiv.org/pdf/2501.09747): Discrete action tokens, standard autoregressive generation 
- [Flow Matching (FM)](https://arxiv.org/pdf/2410.24164v1): Continuous actions, flow-based generative modeling

Both modes are in the test script, debug!

Two additional notes:
- In in the script it is hardcoded: small_model=True, and not the pretrained Qwen model.
- This is not the cleanest or most elegant implementation, but it is probably the easiest to debug and learn from.

## References

- Pi0 (flow-based): https://arxiv.org/pdf/2410.24164v1
- Pi0-AR (autoregressive): https://arxiv.org/pdf/2501.09747