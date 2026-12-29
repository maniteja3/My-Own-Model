# HELIOS AI instruction-tuning examples

These small, original examples were written for HELIOS AI's educational
instruction-tuning exercise. They are synthetic/simple examples, not a
representative assistant benchmark, and no third-party instruction dataset is
included. These files are dedicated to the public domain under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).

The data is split into train, validation, and test JSONL files. The test file
is held out by the training script. Each line has an `instruction` and a
`response`. The limited vocabulary and simple tasks are chosen to work with
the existing character tokenizer; do not interpret scores on this tiny set as
general instruction-following ability.
