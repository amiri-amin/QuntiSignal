# QuntiSignal

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Built%20with-PyTorch-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Based on EnCodec](https://img.shields.io/badge/Based%20on-EnCodec-6f42c1.svg)](https://github.com/facebookresearch/encodec)

**QuntiSignal** is a neural audio-signal compression research project that extends Meta's
[EnCodec](https://github.com/facebookresearch/encodec) architecture with a novel
**fusion quantizer** and attention/Hilbert-transform-based signal processing. It trains an
EnCodec-style encoder–decoder with an adversarial (GAN) objective on drum audio from the
Expanded Groove MIDI Dataset (e-gmd).

> Developed by **Amin Amiri**. Built upon the open-source EnCodec, MelGAN, and Google
> Research codebases — see [Attribution](#attribution) and the [`NOTICE`](./NOTICE) file.

---

## Key contribution: `FusionQuantizerAmin`

The core research contribution is a **fusion quantizer** (`FusionQuantizerAmin`, in
[`quantization/core_vq.py`](./quantization/core_vq.py)) that combines two vector
quantization strategies at every level of a multi-level codebook and fuses their outputs:

- **Residual branch** (`levels_R`) — classic residual vector quantization, where each level
  quantizes the residual left over from the previous level.
- **Hierarchical branch** (`levels_H`) — a parallel hierarchical quantization of the
  embedding.
- The quantized outputs of both branches are **fused** (averaged) and their losses combined,
  yielding a richer discrete representation than either strategy alone.

This is paired with attention-based and Hilbert-transform signal modifications on top of the
EnCodec encoder/decoder and streaming transformer.

---

## Repository layout

| Path | Description |
| ---- | ----------- |
| `training.py` | Training loop (encoder/decoder + multi-scale STFT discriminator, GAN objective) — **original work** |
| `customAudioDataset.py` | Audio dataset loader driven by CSV manifests — **original work** |
| `quantization/core_vq.py` | Vector quantization core, including `FusionQuantizerAmin` — **original contribution** on an EnCodec base |
| `quantization/vq.py` | Quantizer wrapper wiring `FusionQuantizerAmin` into the model |
| `model.py` | EnCodec-style model definition (encoder, decoder, quantizer) |
| `modules/` | Network building blocks (SEANet, conv, LSTM, streaming transformer, norm) |
| `msstftd.py` | Multi-scale STFT discriminator |
| `compress.py`, `binary.py` | Encoding / bitstream utilities |
| `testing.py`, `decode_file.py` | Inference and file decoding |
| `audio_to_mel.py` | Mel-spectrogram transform (from MelGAN) |
| `ged.py` | Groove Evaluation Distance metric (Google Research, Apache-2.0) |
| `sbatch.qsub` | Example SLURM job script for cluster training |
| `audio/` | Sample drum audio clips |

---

## Requirements

- Python 3.9+
- A CUDA-capable GPU is strongly recommended for training
- See [`requirements.txt`](./requirements.txt): PyTorch, torchaudio, librosa, soundfile,
  numpy, pandas, einops, and TensorFlow (used only by `ged.py`)

```bash
python -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

Training uses the **Expanded Groove MIDI Dataset (e-gmd)**:
<https://magenta.tensorflow.org/datasets/e-gmd>

The CSV manifests (`fileTRAIN.csv`, `fileTEST.csv`, `fileVALIDATION.csv`, `e-gmd-v100.csv`)
list the audio files used for each split. Update the `csv_path` and `data_path` in
`training.py` to point at your local copy of the dataset.

## Training

Key hyperparameters are defined at the top of [`training.py`](./training.py)
(`BATCH_SIZE`, `TENSOR_CUT`, `MAX_EPOCH`, `SAVE_FOLDER`). To start training:

```bash
python training.py
```

Checkpoints are written to `SAVE_LOCATION` after each epoch. On a SLURM cluster, adapt and
submit [`sbatch.qsub`](./sbatch.qsub).

## Inference

Use `testing.py` to run a trained model, or `decode_file.py` to decode an encoded file.

> **Note:** As in upstream EnCodec, the quantization codebooks are updated during the
> forward pass. Put the model in evaluation mode for real-world usage so the codebooks are
> not further modified.

---

## Attribution

QuntiSignal is a research project built on top of several open-source works. The original
contributions (the `FusionQuantizerAmin` quantizer, the training pipeline, the custom audio
dataset, and the attention/Hilbert-transform signal modifications) are authored by
**Amin Amiri**. The project incorporates and redistributes portions of:

- **EnCodec** — Meta Platforms, Inc. (MIT) — <https://github.com/facebookresearch/encodec>
- **MelGAN** — Descript, Inc. (MIT) — <https://github.com/descriptinc/melgan-neurips>
- **Groove Evaluation Distance (`ged.py`)** — Google Research (Apache-2.0)

The per-file copyright headers and the [`NOTICE`](./NOTICE) file document these components
and must be retained in any redistribution.

## Citation

If you build on the original EnCodec, MelGAN, or e-gmd works, please cite them:

```bibtex
@article{defossez2022highfi,
  title={High Fidelity Neural Audio Compression},
  author={D\'efossez, Alexandre and Copet, Jade and Synnaeve, Gabriel and Adi, Yossi},
  journal={arXiv preprint arXiv:2210.13438},
  year={2022}
}

@article{Melgan,
  title={MelGAN: Generative Adversarial Networks for Conditional Waveform Synthesis},
  author={Kumar, Kundan and Kumar, Rithesh and de Boissiere, Thibault and Gestin, Lucas and Teoh, Wei Zhen and Sotelo, Jose and de Brebisson, Alexandre and Bengio, Yoshua and Courville, Aaron},
  journal={arXiv preprint arXiv:1910.06711},
  year={2019}
}

@misc{egmd,
  title={Improving Perceptual Quality of Drum Transcription with the Expanded Groove MIDI Dataset},
  author={Callender, Lee and Hawthorne, Curtis and Engel, Jesse},
  year={2020},
  eprint={2004.00188},
  archivePrefix={arXiv},
  primaryClass={cs.SD}
}
```

If you use the QuntiSignal contributions (the fusion quantizer or training code), a citation
or acknowledgement of this repository is appreciated.

## License

Released under the [MIT License](./LICENSE) for the original contributions of Amin Amiri,
subject to the third-party licenses documented in [`NOTICE`](./NOTICE). © 2024 Amin Amiri.
