# VAP Baseline

Voice Activity Projection (VAP) baseline from [Ekstedt & Skantze, Interspeech 2022](https://arxiv.org/abs/2205.09812).

This is a vendored copy of the VAP model used for baseline comparison in our paper. The original implementation is available at the [VAP repository](https://github.com/ErikEkworthy/VoiceActivityProjection).

## Usage

VAP is used as a baseline in our evaluation scripts. The model checkpoint should be placed at:
```
baselines/vap/example/checkpoints/VAP_state_dict.pt
```

## Citation

```bibtex
@inproceedings{ekstedt2022vap,
  title={Voice Activity Projection: Self-supervised Learning of Turn-taking Events},
  author={Ekstedt, Erik and Skantze, Gabriel},
  booktitle={Interspeech},
  year={2022}
}
```
