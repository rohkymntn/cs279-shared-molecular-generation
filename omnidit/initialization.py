# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Function-preserving depth expansion for the shared DiT trunk."""
import torch


def expand_depth_state(source,target):
    old=sorted({int(key.split('.')[1]) for key in source if key.startswith('blocks.')})
    if old!=list(range(len(old))) or not old:
        raise ValueError('Source transformer layers must be contiguous')
    if len(target.blocks)<=len(old):
        raise ValueError('Depth expansion requires more transformer layers')
    state=dict(source);width=target.config.width
    for index in range(len(old),len(target.blocks)):
        prefix=f'blocks.{index}.';source_prefix=f'blocks.{index%len(old)}.'
        for key,value in source.items():
            if key.startswith(source_prefix):state[prefix+key[len(source_prefix):]]=value.clone()
        # AdaLN gates multiply the attention, text and feed-forward residuals.
        # Setting their complete projection rows to zero makes appended blocks
        # identity functions for every timestep and text condition.
        for suffix in ['ada.1.weight','ada.1.bias']:
            state[prefix+suffix][6*width:]=0
        if target.config.frame_refinement:
            for suffix,value in target.frame_updates[index].state_dict().items():
                state[f'frame_updates.{index}.{suffix}']=value.clone()
    return state,{'source_layers':len(old),'target_layers':len(target.blocks),
                  'method':'Append copied blocks with zero residual gates and zero pose updates'}
