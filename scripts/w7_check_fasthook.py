"""Check that w7_fasthook gives bit-identical generations to the official hook, and time both.

Uses a trained run dir (bank/heads/train) and N training rows, calls the official intervention_generate (exactly as
train_llama.py's eval_model does) with the official hook, then with the fast hook.
Usage (server, pr env): python scripts/w7_check_fasthook.py --official <Pri-DDXPlus dir> --model <llama> --bert <bert>
       --run <run dir> --data <train jsonl> --sa <symptom_antecedent.json> [--n 3]
"""
import argparse
import glob
import os
import sys
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    for a in ("--official", "--model", "--bert", "--run", "--data", "--sa"):
        ap.add_argument(a, required=True)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, args.official)
    sys.path.insert(0, os.path.join(args.official, "Training"))
    sys.path.insert(0, here)
    os.chdir(os.path.join(args.official, "Training"))
    import llama  # noqa: E402
    import llama.modeling_llama as mm  # noqa: E402
    import w7_fasthook  # noqa: E402
    from transformers import AutoTokenizer, BertModel  # noqa: E402
    import train_llama as tl  # official module (dataset class)  # noqa: E402

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    tok.padding_side = "left"
    model = llama.LlamaForCausalLM.from_pretrained(
        args.model, device_map=dev, bank_intervention_dir=os.path.join(args.run, "bank"), use_agg=True,
        inter_heads_path=os.path.join(args.run, "heads", "common_top_head.pkl"),
        evidences_path=os.path.join(args.run, "heads", "evidences_list.pkl"))
    pth = sorted(glob.glob(os.path.join(args.run, "train", "*_head_out_intervention.pth")))
    if pth:
        sd = model.state_dict()
        sd.update(torch.load(pth[-1], map_location="cuda:0", weights_only=True))
        model.load_state_dict(sd)
    model.eval()
    bert = BertModel.from_pretrained(args.bert, device_map=dev).eval()
    btok = AutoTokenizer.from_pretrained(args.bert, use_fast=False)
    ds = tl.SupervisedDataset(args.data, tok, symptom_antecedent_data_path=args.sa, candidate_level=[2])
    rows = [ds[i] for i in range(args.n)]
    outs = {}
    for name in ("official", "fast"):
        if name == "fast":
            w7_fasthook.install()
        t0 = time.time()
        with torch.no_grad():
            outs[name] = [model.intervention_generate(input=r, tokenizer=tok, device=dev, auxiliary_model=bert,
                                                      auxiliary_tokenizer=btok) for r in rows]
        print(f"{name}: {(time.time() - t0) / len(rows):.1f} s/example", flush=True)
    same = [a == b for a, b in zip(outs["official"], outs["fast"])]
    print("identical:", same)
    for a, b in zip(outs["official"], outs["fast"]):
        if a != b:
            print("OFFICIAL:", a[:300]); print("FAST    :", b[:300])
    print("W7_FASTHOOK_OK" if all(same) else "W7_FASTHOOK_MISMATCH")


if __name__ == "__main__":
    main()
