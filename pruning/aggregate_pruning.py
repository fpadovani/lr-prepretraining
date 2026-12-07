import fire
from safetensors import safe_open
import numpy as np
import glob
import os


def get_log_alpha_heads(filename, num_layers, num_heads):
    try:
        with safe_open(filename, framework="pt", device="cpu") as f:
            ret = np.empty((num_layers, num_heads))
            for key in f.keys():
                if "log_alpha" in key:
                    # works for both:
                    #   gpt_neox.layers.1.attention.log_alpha_heads  (NeoX)
                    #   transformer.h.1.attn.log_alpha_heads          (GPT-2)
                    parts = key.split(".")
                    idx = int(parts[2])
                    ret[idx] = f.get_tensor(key).float().numpy()
            return ret
    except Exception as e:
        print(f"Error reading safetensors file: {e}")
        return None


def main(super_dir, num_layers=4, num_heads=8):
    np.random.seed(0)
    dirs = glob.glob(super_dir + "/*/")
    print(super_dir)
    num_masks = len(dirs)
    total_heads = num_layers * num_heads

    alpha_head_stack = np.zeros((num_layers, num_heads, num_masks))
    for i, dir in enumerate(dirs):
        ckpt_file = os.path.join(dir, "checkpoint-5000/", "model.safetensors")
        log_alpha_heads = get_log_alpha_heads(ckpt_file, num_layers, num_heads)
        if log_alpha_heads is not None:
            alpha_head_stack[:, :, i] = log_alpha_heads

    aggregated_params = np.min(alpha_head_stack, axis=2)

    heads_remaining = np.sum(aggregated_params > 0)
    print(f"% remaining heads: {heads_remaining / total_heads:.3f}  ({heads_remaining}/{total_heads})")

    output_path = os.path.join(super_dir, "aggregated_params.npy")
    np.save(output_path, aggregated_params)

    output_path_flipped = os.path.join(super_dir, "aggregated_params_flipped.npy")
    np.save(output_path_flipped, -aggregated_params)

    p = heads_remaining / total_heads
    for i in range(5):
        random_params = np.random.choice([1, -1], (num_layers, num_heads), [p, 1 - p]) * 5
        output_name = os.path.join(super_dir, f"random_params_{i}.npy")
        np.save(output_name, random_params)


if __name__ == "__main__":
    fire.Fire({"main": main})
