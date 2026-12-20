# NLLB-200 model files for the Tilmach app

ONNX int8 export of Meta's [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) translation model,
used on the phone by the Tilmach voice translator. Files are in the release `nllb600m`.

- `encoder_model.onnx`, `decoder_model_merged.onnx`: the model (dynamic int8)
- `nllb-vocab.tsv`, `nllb-langs.json`: tokenizer tables
- `tools/model/export_nllb.py`: how the files were made

## License
The model is by Meta AI and licensed **CC-BY-NC-4.0** (attribution, non-commercial use only).
See https://creativecommons.org/licenses/by-nc/4.0/
