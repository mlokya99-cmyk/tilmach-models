"""Exports Meta's NLLB-200 translation model to quantized ONNX for on-phone use, plus the tokenizer
tables the Android app reads, test vectors, and a small Uyghur quality check. Runs on GitHub Actions."""
import json, os, sys, time, shutil
from pathlib import Path
import numpy as np

MODEL = os.environ.get("MODEL", "facebook/nllb-200-distilled-600M")
TAG = os.environ.get("TAG", "nllb600m")
OUT = Path(os.environ.get("OUT", "out")) / TAG
FP = OUT / "fp32"; Q = OUT / "int8"
for d in (FP, Q): d.mkdir(parents=True, exist_ok=True)
report = {"model": MODEL}

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, NllbTokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
slow = NllbTokenizer.from_pretrained(MODEL)

# ---------- 1. tokenizer tables ----------
import sentencepiece.sentencepiece_model_pb2 as pb
mp = pb.ModelProto(); mp.ParseFromString(open(slow.vocab_file, "rb").read())
report["spm"] = {
    "model_type": int(mp.trainer_spec.model_type),  # 1 unigram, 2 bpe
    "normalizer": mp.normalizer_spec.name,
    "add_dummy_prefix": mp.normalizer_spec.add_dummy_prefix,
    "remove_extra_whitespaces": mp.normalizer_spec.remove_extra_whitespaces,
    "escape_whitespaces": mp.normalizer_spec.escape_whitespaces,
    "pieces": len(mp.pieces), "byte_fallback": mp.trainer_spec.byte_fallback,
}
with open(Q / "nllb-vocab.tsv", "w", encoding="utf-8") as f:
    for p in mp.pieces:
        hid = tok.convert_tokens_to_ids(p.piece)
        f.write(f"{hid}\t{p.score:.6f}\t{int(p.type)}\t{p.piece}\n")
langs = {c: tok.convert_tokens_to_ids(c) for c in tok.additional_special_tokens if "_" in c}
special = {"bos": tok.bos_token_id, "eos": tok.eos_token_id, "pad": tok.pad_token_id, "unk": tok.unk_token_id,
           "decoder_start": 2, "vocab_size": len(tok)}
json.dump({"model_type": int(mp.trainer_spec.model_type), "langs": langs, "special": special}, open(Q / "nllb-langs.json", "w"), ensure_ascii=False, indent=0)

samples = [
    ("eng_Latn", "Hello, how are you? I'm looking for the bus station."),
    ("eng_Latn", "The meeting starts at 9:30 tomorrow, don't be late!"),
    ("uig_Arab", "ياخشىمۇسىز، قانداق ئەھۋالىڭىز؟"),
    ("uig_Arab", "مەن ئەتە سائەت ئوندا دوختۇرخانىغا بارىمەن."),
    ("uig_Arab", "بۇ نەرسىنىڭ باھاسى قانچە پۇل؟ ئازراق كېمەيتىپ بېرەمسىز؟"),
    ("arb_Arab", "مرحبا، كيف حالك؟ أين أقرب صيدلية؟"),
    ("tur_Latn", "Merhaba, bu otobüs havalimanına gidiyor mu?"),
    ("zho_Hans", "你好，请问这个多少钱？"),
    ("rus_Cyrl", "Здравствуйте! Сколько это стоит?"),
    ("eng_Latn", "  multiple   spaces\tand\ttabs, «quotes» — dashes… and émojis 😀 ½ ﬁ"),
]
vec = []
for lang, text in samples:
    tok.src_lang = lang
    ids = tok(text)["input_ids"]
    vec.append({"lang": lang, "text": text, "ids": ids, "pieces": tok.convert_ids_to_tokens(ids)})
json.dump(vec, open(OUT / "tokenizer-vectors.json", "w"), ensure_ascii=False, indent=1)

# ---------- 2. ONNX export + int8 ----------
if os.environ.get("SKIP_ONNX") != "1":
    from optimum.exporters.onnx import main_export
    t = time.time()
    # The fp32 decoders are over the 2 GB protobuf limit, so optimum cannot merge them itself:
    # export them separately, quantize to int8 (small enough), then merge the int8 decoders.
    main_export(MODEL, output=FP, task="text2text-generation-with-past", no_post_process=True)
    report["export_s"] = round(time.time() - t)
    report["fp32_files"] = sorted(os.listdir(FP))
    from onnxruntime.quantization import quantize_dynamic, QuantType
    for name in ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]:
        t = time.time()
        quantize_dynamic(str(FP / name), str(Q / name), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gather"], per_channel=False, reduce_range=False)
        report[f"q_{name}_s"] = round(time.time() - t)
    from optimum.onnx import merge_decoders
    t = time.time()
    merge_decoders(decoder=str(Q / "decoder_model.onnx"), decoder_with_past=str(Q / "decoder_with_past_model.onnx"),
                   save_path=str(Q / "decoder_model_merged.onnx"), strict=False)
    report["merge_s"] = round(time.time() - t)
    for name in ["decoder_model.onnx", "decoder_with_past_model.onnx"]:
        (Q / name).unlink()
    for extra in Q.glob("*.onnx_data"): extra.unlink()
    report["sizes_mb"] = {p.name: round(p.stat().st_size / 1e6, 1) for p in Q.iterdir()}

    # ---------- 3. greedy decoding with onnxruntime, exactly as the app does ----------
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    enc = ort.InferenceSession(str(Q / "encoder_model.onnx"), so)
    dec = ort.InferenceSession(str(Q / "decoder_model_merged.onnx"), so)
    report["io"] = {
        "enc_in": [(i.name, i.type, i.shape) for i in enc.get_inputs()],
        "enc_out": [(i.name, i.type, i.shape) for i in enc.get_outputs()],
        "dec_in": [(i.name, i.type, i.shape) for i in dec.get_inputs()],
        "dec_out": [(i.name, i.type, i.shape) for i in dec.get_outputs()],
    }
    dec_inputs = {i.name: i for i in dec.get_inputs()}
    past_names = [n for n in dec_inputs if n.startswith("past_key_values")]

    def translate(text, src, tgt, max_new=200):
        tok.src_lang = src
        ids = np.array([tok(text)["input_ids"]], dtype=np.int64)
        mask = np.ones_like(ids)
        h = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        heads = dec_inputs[past_names[0]].shape[1]; hd = dec_inputs[past_names[0]].shape[3]
        heads = heads if isinstance(heads, int) else 16; hd = hd if isinstance(hd, int) else 64
        past = {n: np.zeros((1, heads, 0, hd), dtype=np.float32) for n in past_names}
        out = [2, langs[tgt]]
        feed_ids = np.array([out], dtype=np.int64)
        use_cache = False
        steps = 0
        while steps < max_new:
            feeds = {"input_ids": feed_ids, "encoder_attention_mask": mask, "encoder_hidden_states": h,
                     "use_cache_branch": np.array([use_cache])}
            feeds.update(past)
            res = dec.run(None, feeds)
            names = [o.name for o in dec.get_outputs()]
            r = dict(zip(names, res))
            nxt = int(np.argmax(r["logits"][0, -1]))
            out.append(nxt); steps += 1
            if nxt == 2: break
            for n in past_names:
                pn = n.replace("past_key_values", "present")
                if use_cache and ".encoder." in n:
                    continue  # encoder cache stays as computed on the first step
                past[n] = r[pn]
            use_cache = True
            feed_ids = np.array([[nxt]], dtype=np.int64)
        return tok.decode(out[2:], skip_special_tokens=True), out

    # reference from transformers for the same inputs
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
    def ref(text, src, tgt):
        tok.src_lang = src
        enc_in = tok(text, return_tensors="pt")
        o = model.generate(**enc_in, forced_bos_token_id=langs[tgt], num_beams=1, do_sample=False, max_new_tokens=200)
        return tok.decode(o[0], skip_special_tokens=True), o[0].tolist()

    sys.path.insert(0, str(Path(__file__).parent))
    from eval_sentences import PAIRS
    rows = []
    for src, tgt, text in PAIRS:
        t = time.time(); onnx_text, onnx_ids = translate(text, src, tgt); dt = time.time() - t
        ref_text, ref_ids = ref(text, src, tgt)
        rows.append({"src": src, "tgt": tgt, "text": text, "int8_onnx": onnx_text, "fp32_ref": ref_text,
                     "ms": round(dt * 1000), "ids": onnx_ids})
        print(src, "->", tgt, "|", text, "|", onnx_text, "|", ref_text, flush=True)
    json.dump(rows, open(OUT / "eval.json", "w"), ensure_ascii=False, indent=1)
    shutil.rmtree(FP)

json.dump(report, open(OUT / "report.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(report, ensure_ascii=False, indent=1)[:4000])
