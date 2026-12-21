import json, torch as t, struct, pathlib
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM
from tokenizers import Tokenizer

root = pathlib.Path("models")


def load(layers=27, device=1):
    t.manual_seed(42)
    cfg = DeepseekV2Config.from_pretrained(root)
    cfg.num_hidden_layers = layers
    cfg._attn_implementation = "eager"
    if layers == 27:
        model, info = DeepseekV2ForCausalLM.from_pretrained(
            root,
            config=cfg,
            dtype=t.bfloat16,
            output_loading_info=True,
            attn_implementation="eager",
        )
        assert not any(info.values()), info
    else:
        # Prefix test only. No logits or generation from a truncated model.
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Model
        from transformers.modeling_utils import no_init_weights

        with no_init_weights():
            model = DeepseekV2Model(cfg).bfloat16()
        model.norm.weight.data.fill_(1)
        with open(root / ("prefix" if layers == 2 else "extended"), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            for key, v in model.named_parameters():
                if key == "norm.weight":
                    continue
                a, b = h["model." + key]["data_offsets"]
                f.seek(8 + n + a)
                v.data.copy_(
                    t.frombuffer(bytearray(f.read(b - a)), dtype=t.bfloat16).view_as(v)
                )
    return model.eval().to(device)


def prompts():
    tok = Tokenizer.from_file("models/tokenizer.json")
    data = []
    for line in open("datasets/prompts.tsv"):
        task, p = line.strip().split("\t")
        ids = tok.encode(p.replace("\\n", "\n"), add_special_tokens=False).ids
        data.append((task, [100000] + ids))
    return data
