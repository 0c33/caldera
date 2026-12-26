# Vega 20 (`gfx906`)

Instinct MI50 and MI60, Radeon VII and Radeon Pro VII. These cards are older than anything the HIP kernels were written for: waves have 64 lanes only, there are no matrix instructions (WMMA), and HIP reports them as compute capability 9.0. What they do have is 1 TB/s of memory and 4-byte integer dot products, so they get kernels of their own.

**What runs:** Muse Glimmer 1.5 30B from an `NVFP4` pack, with its DFlash 2 drafter, text only. Tested on two 16 GB Radeon Pro VII cards on Linux. Not tested: one 32 GB card, pictures, `STQ` packs, Windows. The other models are not ported: they are left out of the build.

## Build and run

`gfx906` is built alone, not beside RDNA targets, because its kernels are chosen when the engine is compiled:

```sh
cmake --workflow --preset hip-vega20        # or ./scripts/install.sh, which finds the card
```

Two 16 GB cards, the layers split between them:

```sh
bin/basalt serve Muse-Glimmer-1.5-30B-NVFP4.basalt --gpu 0,1 --gpu-mode split --gpu-share 58,42 --kv int8 --spec 7
```

- `--gpu-share 58,42` gives equal cards 25 and 27 layers. The first card also holds the output head and the drafter (the token table goes to system RAM), and with this cut both are busy the same time while a prompt is read.
- `--spec 7` drafts up to 7 tokens a window. It was 5 to 9% faster than 16 on the three texts below.
- `--kv int8` takes half the memory of `fp16`. The attention kernels read both.

## Speed

Two Radeon Pro VII (16 GB, 90 W power limit each), Linux, ROCm 7.14, layers cut 25/27, `int8` cache, one request, greedy. The generic column is the same engine built with `-DBASALT_V20=OFF`.

| Request | Prompt read | Generic | Decode (200 tokens) | Generic |
| --- | ---: | ---: | ---: | ---: |
| Code, 171-token prompt | 0.65 s | 40.4 s | 56.9 tok/s | 4.5 tok/s |
| Prose, 173 | 0.65 s | 40.3 s | 66.9 tok/s | 5.3 tok/s |
| Reasoning, 199 | 0.77 s | 40.9 s | 83.7 tok/s | 7.8 tok/s |
| 1,166 | 2.3 s (513 tok/s) | 146 s (8 tok/s) | | |
| 4,166 | 7.1 s (585 tok/s) | | | |
| 7,165 | 12.2 s (589 tok/s) | | | |

While decoding, the cards of a split take turns, so two cards are no faster than one would be; the second one is there for its memory. While a prompt is read both work at once, each on its own 256 rows.

## Quality

Against the generic kernels on the same pack, the same forced tokens. A reference in BF16 was not measured.

| Text | Rows | Mean KL divergence | Same top token | Perplexity |
| --- | ---: | ---: | ---: | --- |
| Prose | 1,599 | 0.0047 | 96.3% | 13.571 to 13.477 (-0.7 ± 0.3%) |
| Code | 1,599 | 0.0038 | 98.3% | 2.424 to 2.432 (+0.3 ± 0.3%) |
| Prose after a 2,400-token prompt | 199 | 0.0149 | 95.0% | 2.422 to 2.442 (+0.8 ± 0.7%) |

## How it works

- **Weights** (`src/kernels/v20/nvfp4_v20.cu`): when a pack is loaded, its NVFP4 matrices are reordered in place into tiles of 64 rows, a row a lane.
- **Products:** 4-bit weights with 8-bit activations (W4A8), for decode windows and for prompts, where the RDNA paths read prompts with 4-bit activations. An activation is rounded against the largest of its 64 neighbours. The inner loops are inline assembly that `src/kernels/v20/gen_nvfp4_v20.py` writes at build time.
- **Attention** (`src/kernels/v20/attn_v20.cuh`): queries sit in scalar registers, so a dot product with 64 keys is one vector instruction a word. A row's bits do not depend on the rows beside it or on how a prompt is cut.
- **Prompts on two cards** (`src/models/museglimmer/split_forward.cpp`): chunks have 256 rows and cross through page-locked memory with room for two, so a card starts the next chunk while the other one finishes this one. This part is shared by every split, but has only been run on `gfx906`.

`-DBASALT_V20=OFF` builds the generic HIP kernels for the same card. They give correct results and are far slower; the option is there to compare with.

## Limits

- A repeated prompt is reused up to the end of a turn or of the system prompt. A long message whose last line changed is read again from its start, because the sliding-window layers keep only their last 3,072 positions.
- `gfx906` cannot be combined with RDNA targets in one build and use its own kernels.

## Tests

`nvfp4_v20_test` and `museglimmer_attn_v20_test` check the kernels against references in double precision, over all widths and with rows cut in different ways. With `--bench` they print times instead.
