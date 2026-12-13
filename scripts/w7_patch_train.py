"""Write memory-fixed copies of two official scripts (week7_report.md §2.6); numerics are unchanged.

1) bankConstruction/get_activations_w7.py: the official loop keeps `arr[:, -1, :]` slices, which are numpy VIEWS that
   pin the whole (layers x seq x 4096) array (~100 MB per prompt; ~1.2 TB for 11,802 prompts). On 14/11 two parallel
   runs exhausted the host RAM. Patched: `.copy()` of the last-token slice (identical values).
2) Training/train_llama_w7.py = official train_llama.py with one memory change, plus (if W7_FASTHOOK=1) the cached
   eval hook of scripts/w7_fasthook.py (bit-identical generations, checked by scripts/w7_check_fasthook.py: 3/3 equal,
   38.6 -> 14.7 s per generated example).

Official loop: train_loss += orpo_loss + LM_loss for every example, and train_loss.backward() only every
gradients_accumulation_steps examples, so ~5 examples x 3 fp32 forward graphs stay alive (OOM on a 46 GB L40).
Patched: backward right after each example; optimizer.step() at the same indices. The accumulated gradient is the
same sum (only float summation order changes). optimizer.zero_grad() at each epoch start mirrors the official reset
of train_loss (leftover examples of an epoch are dropped, as in the official code).
Usage: python -I scripts/w7_patch_train.py <official Training dir>
"""
import os
import sys


def sub_once(s, old, new):
    assert s.count(old) == 1, f"expected exactly one occurrence of: {old!r}"
    return s.replace(old, new)


def main():
    d = sys.argv[1]
    b = os.path.join(os.path.dirname(d.rstrip("/")), "bankConstruction")
    a = open(f"{b}/get_activations.py").read()
    a = sub_once(a, "chunk_layer_wise_activations.append(layer_wise_activations[:,-1,:])",
                 "chunk_layer_wise_activations.append(layer_wise_activations[:,-1,:].copy())  # w7 patch")
    a = sub_once(a, "chunk_head_wise_activations.append(head_wise_activations[:,-1,:])",
                 "chunk_head_wise_activations.append(head_wise_activations[:,-1,:].copy())  # w7 patch")
    open(f"{b}/get_activations_w7.py", "w").write(a)
    print("wrote", f"{b}/get_activations_w7.py")
    s = open(f"{d}/train_llama.py").read()
    s = sub_once(s, "import llama\nimport transformers\n",
                 "import llama\nimport transformers\n"
                 "if os.environ.get('W7_FASTHOOK') == '1':  # w7 patch: cached, bit-identical eval hook (w7_fasthook.py)\n"
                 "    sys.path.insert(0, os.environ['W7_SCRIPTS']); import w7_fasthook; w7_fasthook.install()\n")
    s = sub_once(s, "            train_loss+=orpo_loss\n            train_loss+=LM_loss\n",
                 "            (orpo_loss + LM_loss).backward()  # w7 patch: per-example backward\n")
    s = sub_once(s, "                train_loss.backward()\n", "")
    s = sub_once(s, "        train_loss = 0\n        for idx, example in enumerate(tqdm(train_dataset)):",
                 "        train_loss = 0\n        optimizer.zero_grad()  # w7 patch: drop leftover grads like the official reset\n"
                 "        for idx, example in enumerate(tqdm(train_dataset)):")
    open(f"{d}/train_llama_w7.py", "w").write(s)
    print("wrote", f"{d}/train_llama_w7.py")


if __name__ == "__main__":
    main()
