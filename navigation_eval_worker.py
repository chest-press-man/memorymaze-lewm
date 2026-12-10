import sys, json, base64, contextlib
with contextlib.redirect_stdout(sys.stderr):
    import numpy as np
    from memory_maze import tasks

def main():
    env=None
    try:
        for line in sys.stdin:
            req=json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if req['cmd']=='reset':
                    if env is not None: env.close()
                    env=tasks.memory_maze_9x9(global_observables=True,image_only_obs=False,camera_resolution=64,control_freq=4.,discrete_actions=True,seed=int(req['seed']),randomize_colors=False)
                    ts=env.reset()
                elif req['cmd']=='step':
                    ts=env.step(int(req['action']))
                elif req['cmd']=='close': break
                else: raise ValueError(req)
                rgb=np.asarray(ts.observation['image'])
                assert rgb.shape==(64,64,3) and rgb.dtype==np.uint8
            print(json.dumps({'rgb':base64.b64encode(rgb.tobytes()).decode(),'last':bool(ts.last()),'agent_pos':np.asarray(ts.observation['agent_pos']).tolist(),'targets_pos':np.asarray(ts.observation['targets_pos']).tolist(),'targets_vec':np.asarray(ts.observation['targets_vec']).tolist(),'maze_layout':np.asarray(ts.observation['maze_layout']).tolist()}),flush=True)
    finally:
        if env is not None: env.close()
if __name__=='__main__': main()
