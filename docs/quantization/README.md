
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Quantization Notes (`Q8_0` & Mixed Precision)

LocalTune provides `Q8_0` block quantization and mixed-precision
storage primitives:

- `native/finetune_ops/core/quant_ops.h` & `quant_io.{h,cpp}`
- `native/finetune_ops/core/dtype.h` (including FP16 subnormal precision fix)
- `LoRALinear::quantize_base_weight_q8_0(allow_skip)` / `adopt_quantized_weight()` / `dequantize_to_fp32()`

## Verification scope

- **Synthetic unit tests verified in LocalTune:** `DTypeMixedPrecision` (`PASS` Debug & Release).
- **Real-weight quantization accuracy/throughput:** **Not re-verified in LocalTune** because real pretrained checkpoints are absent from this offline workspace. See [HISTORICAL_VALIDATION.md](../HISTORICAL_VALIDATION.md) for prior reference benchmark measurements.
