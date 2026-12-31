"""Independent, CPU-only local Transformers reference."""
from common import MODEL
import json
import sys
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import BertConfig, BertModel
from safetensors.torch import load_file


class Reference:
    def __init__(self):
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        self.tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=256)
        cfg = BertConfig.from_json_file(str(MODEL / "config.json"))
        cfg._attn_implementation = "eager"
        with torch.device("meta"):
            self.model = BertModel(cfg)
        state = load_file(str(MODEL / "model.safetensors"), device="cpu")
        state.pop("embeddings.position_ids", None)
        self.model.load_state_dict(state, strict=True, assign=True)
        self.model.eval()

    @torch.inference_mode()
    def run(self, text, diagnostic=False, pad=None):
        enc = self.tok.encode(text)
        if pad:
            enc.pad(pad)
        ids = torch.tensor([enc.ids])
        mask = torch.tensor([enc.attention_mask])
        types = torch.tensor([enc.type_ids])
        pos = torch.arange(ids.size(1))[None, :]
        out = self.model(input_ids=ids, attention_mask=mask, token_type_ids=types,
                         position_ids=pos, output_hidden_states=diagnostic)
        mean = (out.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        values = torch.nn.functional.normalize(mean, dim=1)[0].tolist()
        states = []
        if diagnostic:
            states = [v.flatten().tolist() for v in (*out.hidden_states, mean)]
        return values, states, (enc.ids, enc.type_ids, enc.attention_mask, pos[0].tolist())


if __name__ == "__main__":
    t = time.perf_counter()
    ref = Reference()
    print(json.dumps({"load_ms": (time.perf_counter()-t)*1000}))
    for text in Path(sys.argv[1]).read_text(encoding="utf8").splitlines():
        times = []
        for _ in range(int(sys.argv[2])+1):
            t = time.perf_counter()
            v, _, tokens = ref.run(text)
            times.append((time.perf_counter()-t)*1000)
        print(json.dumps(dict(text=text, tokens=len(tokens[0]), values=v,
                              first_ms=times[0], samples=times[1:])))
