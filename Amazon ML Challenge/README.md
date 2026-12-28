# Business entity resolution

My code for the Unstop ML Challenge (AMLC26). The task: find which records in three noisy business
directories describe the same company, scored by entity-level macro F0.5.

`pipeline.py` works in three stages:

1. **Clean:** normalise names and addresses (accents, punctuation, word order).
2. **Block:** join records on shared keys, so only likely pairs are compared.
3. **Match:** score each pair with a gradient-boosted classifier, then pick the threshold with the best F0.5 on a validation split.

## Run it

The competition dataset is not included. Put it in `student_resource/dataset/train` and `student_resource/dataset/test`, then:

```bash
bash run_cachyos.sh
```

This creates a virtual environment, installs the requirements and starts the pipeline. It uses `systemd-inhibit`
to keep the laptop awake, so it needs a Linux system with systemd.

MIT licence.
