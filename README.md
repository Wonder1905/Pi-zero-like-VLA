# Qwen2.5-VLA

Vision-Language-Action model for robotics that processes **Text + State + Image + Actions**.

## Setup

```bash
python3 -m venv vla_env
source vla_env/bin/activate
pip install --upgrade pip
pip install -r test_vla_requirements.txt
```

## Test

```bash
# Test both AR and FM modes
python test_vla_standalone.py --mode both

# Test specific modes
python test_vla_standalone.py --mode ar    # Autoregressive only
python test_vla_standalone.py --mode fm    # Flow Matching only
```

## Features

### VLA Model Components
A VLA model ALWAYS processes three input modalities:
1. **Text**: Natural language instructions (e.g., "pick up the red cube")
2. **State**: Physical state vector (robot joint positions, gripper state, etc. - `dim_joint_state=88`)
3. **Image**: Visual observations from robot cameras
4. **Actions**: Output actions (discrete tokens or continuous vectors)

### Two Operation Modes
- **Autoregressive (AR)**: Discrete action tokens, standard autoregressive generation
- **Flow Matching (FM)**: Continuous actions (26-dim vectors), flow-based generative modeling

### Technical Details
- **State embedding**: Converts physical state vector to model hidden size
- **Action prediction**: Multi-step action chunking (30 steps)
- **Vision encoder**: Processes images through vision transformer (requires proper configuration)
- **Apple Silicon optimized**: Runs on MPS (Metal Performance Shaders) for M-series chips

## Current Test Coverage

✅ **Text input**: Token embeddings  
✅ **State input**: Physical state vectors (`batch_size x dim_joint_state`)  
✅ **Action output**: Both discrete (AR) and continuous (FM) modes  
⚠️ **Image input**: Infrastructure ready, requires full vision encoder configuration  

## Notes

- **Image processing**: Available but requires proper vision encoder dimension setup. For production, use the full `Qwen2VLImageProcessor` with pretrained vision weights.
- **Standalone directory**: Uses absolute imports from `transformers` package - no relative imports.
- **Tested on**: Mac M4 Pro with MPS acceleration.
