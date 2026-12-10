# Third-party notices

Original CAPR contributions are released under MIT. This does not
relicense third-party components or the separately downloaded base models.

## d-TreeRPO

The research implementation builds on code from
[THU-BPM/d-TreeRPO](https://github.com/THU-BPM/d-TreeRPO). The following notice
applies to copied or derived portions:

```text
MIT License

Copyright (c) 2026 BPM Team of Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Libraries and base models

- Hugging Face Transformers, TRL, PEFT, Accelerate, and Datasets retain their
  respective upstream licenses and notices. Adapted GRPO trainer code follows
  the TRL implementation; TRL is Apache-2.0. A copy of the upstream
  [Apache-2.0 license](licenses/Apache-2.0.txt) is included for these components.
- The dense base model
  [GSAI-ML/LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct)
  declares MIT in its model card.
- The MoE base model
  [inclusionAI/LLaDA-MoE-7B-A1B-Instruct](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct)
  declares Apache-2.0 in its model card.
- Base weights, benchmark datasets, and the paper PDF are not redistributed
  in this code repository.

When redistributing additional upstream assets, include their original
licenses and notices. See each source repository for authoritative terms.
