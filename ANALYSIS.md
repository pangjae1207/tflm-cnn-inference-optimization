# tflite-micro_base 소스 분석 정리

> Arduino Nano 33 BLE (nRF52840 · Cortex-M4F) 기준
> MNIST INT8 추론 최적화 프로젝트용

---

## 1. 디렉토리 구조 (핵심만)

```
src/
├── tensorflow/lite/micro/
│   ├── kernels/
│   │   ├── cmsis_nn/
│   │   │   ├── conv.cpp              ← CONV_2D 진입점 (TFLM→CMSIS-NN 연결)
│   │   │   ├── fully_connected.cpp
│   │   │   └── ...
│   │   ├── reduce.cpp                ← MEAN op 등록
│   │   └── reduce_common.cpp         ← MEAN 실제 구현 (★ 수정함)
│   ├── micro_interpreter.cpp         ← Invoke() 본체
│   └── micro_profiler.cpp            ← 레이어 시간 측정 (★ %lu 버그 수정함)
│
└── third_party/cmsis_nn/
    ├── Include/
    │   ├── arm_nnfunctions.h         ← 전체 공개 API
    │   ├── arm_nnsupportfunctions.h  ← __SXTB16, read_and_pad 등 인라인 함수
    │   ├── arm_nn_types.h            ← cmsis_nn_dims, cmsis_nn_conv_params 등
    │   └── arm_nn_math_types.h       ← q7_t, q15_t, q31_t 타입 정의
    └── Source/
        ├── ConvolutionFunctions/
        │   ├── arm_convolve_wrapper_s8.c     ← dispatch 분기 (★ 핵심)
        │   ├── arm_convolve_s8.c             ← 실제 conv 본체 (★ 핵심)
        │   ├── arm_convolve_1x1_s8_fast.c    ← 1×1 fast path
        │   ├── arm_convolve_1_x_n_s8.c       ← 1×N fast path
        │   └── arm_nn_mat_mult_kernel_s8_s16.c ← SIMD MAC 핵심 (★ 핵심)
        └── NNSupportFunctions/
            ├── arm_q7_to_q15_with_offset.c   ← im2col INT8→INT16 변환
            ├── arm_nn_mat_mul_core_4x_s8.c   ← MVE 전용 (M4F에선 미사용)
            └── arm_nn_mat_mul_core_1x_s8.c
```

---

## 2. 완전한 Call Path (우리 모델 기준)

```
[mnist_baseline.ino]
interpreter->Invoke()
  │
  ▼
MicroInterpreter::Invoke()                     [micro_interpreter.cpp]
  │  노드 순서대로 반복 실행
  ▼
registration->invoke() → Eval()                [cmsis_nn/conv.cpp]
  │  input->type == kTfLiteInt8 분기
  ▼
EvalQuantizedPerChannel()                      [cmsis_nn/conv.cpp:155]
  │  arm_convolve_wrapper_s8() 호출
  ▼
arm_convolve_wrapper_s8()                      [arm_convolve_wrapper_s8.c:50]
  │
  ├─ padding=0 && stride=1 && filter 1×1  →  arm_convolve_1x1_s8_fast()
  ├─ input H=1 && outW%4=0               →  arm_convolve_1_x_n_s8()
  └─ 그 외 (우리 모델 op1~op5 전부)     →  arm_convolve_s8()
                                                [arm_convolve_s8.c]
       │  im2col: 출력 픽셀 2개씩 INT8→INT16 변환 후 buffer_a에 적재
       │  버퍼 가득 차면 호출
       ▼
       arm_nn_mat_mult_kernel_s8_s16()          [arm_nn_mat_mult_kernel_s8_s16.c]
         SIMD + Loop Unrolling 핵심 함수
```

**MEAN op 경로:**
```
Eval() → EvalMean() → EvalMeanHelper()         [reduce.cpp / reduce_common.cpp]
  │
  ├─ IsGlobalAvgPool() == true  →  EvalGlobalAvgPoolSIMD_INT8()  ← 수정한 경로
  └─ false                      →  EvalIntegerMean<int8_t>()      ← reference 경로
```

---

## 3. arm_convolve_wrapper_s8 dispatch 조건 (소스 확인)

```c
// arm_convolve_wrapper_s8.c:62
if (padding==0 && stride==1 && filter 1×1 && dilation==1)
    → arm_convolve_1x1_s8_fast()   // 가장 빠름

else if (input H==1 && outW%4==0 && dilation_w==1 && filter H==1)
    → arm_convolve_1_x_n_s8()      // 1D 입력 전용

else
    → arm_convolve_s8()             // 우리 모델 전부 여기
```

**우리 모델은 전부 3×3 with padding → 무조건 `arm_convolve_s8` 경로.**

---

## 4. arm_nn_mat_mult_kernel_s8_s16 SIMD 구조

### 2단 Loop Unrolling

```c
// 출력 채널 2-way unrolling
uint16_t row_count = output_ch / 2;   // 2채널씩 처리

while (row_count) {
    // 입력 컬럼 4-way unrolling  
    uint16_t col_count = num_col_a / 4;  // 4원소씩

    while (col_count) {
        // __SXTB16: INT8×4 → packed INT16×2 (1 명령)
        ip_a0 = read_and_pad(ip_a0, &a01, &a02);
        ip_a1 = read_and_pad(ip_a1, &a11, &a12);

        // __SMLAD: dual MAC (1 명령 = 2 곱셈+누산)
        ch_0_out_0 = __SMLAD(a01, b0, ch_0_out_0);
        ch_0_out_1 = __SMLAD(a01, b1, ch_0_out_1);
        ch_1_out_0 = __SMLAD(a11, b0, ch_1_out_0);
        ch_1_out_1 = __SMLAD(a11, b1, ch_1_out_1);
        col_count--;
    }
    row_count--;
}
// 한 col_count 반복 = 8 MAC / ~4 명령어
```

### DSP intrinsic 동작 원리

| intrinsic | 동작 | 명령 수 |
|---|---|---|
| `read_and_pad()` 내 `__SXTB16` | INT8×4 packed → 2개의 q31 (각 packed INT16×2) | 1 |
| `arm_nn_read_q15x2_ia` | INT16×2 packed 읽기 | 1 |
| `__SMLAD(a, b, acc)` | acc += a[15:0]×b[15:0] + a[31:16]×b[31:16] | 1 |

### 조건: `#if defined(ARM_MATH_DSP)`
- Cortex-M4F는 ARM_MATH_DSP 지원 → SIMD 경로 동작
- CMSIS-NN `.c` 파일들은 빌드 플래그로 자동 정의됨
- **tflite-micro 쪽 `.cpp` 파일에서는 `__ARM_FEATURE_DSP` 사용해야 함**

---

## 5. im2col 버퍼 구조

```c
// non-MVE 경로 (Cortex-M4F)
// 출력 픽셀 2개분 입력 패치를 INT16으로 변환해 buffer_a에 적재
q15_t *buffer_a;   // 크기 = 2 × input_ch × kH × kW × sizeof(int16_t)

// 2개 채워지면 arm_nn_mat_mult_kernel_s8_s16() 호출
if (two_column_buf == buffer_a + 2 * input_ch * kernel_y * kernel_x) {
    out = arm_nn_mat_mult_kernel_s8_s16(...);
    two_column_buf = buffer_a;  // 리셋
}
// 홀수개 남으면 scalar fallback으로 처리
```

**2차 최적화 포인트**: 2-column → 4-column으로 늘리면 함수 호출 횟수 절반

---

## 6. MEAN op 상황

### 왜 느린가
- `reduce.cpp`는 `reference_ops::Mean()` 사용
- `kernels/cmsis_nn/` 폴더에 reduce/mean 파일 없음
- CMSIS-NN에 MEAN 최적화 커널 자체가 없음

### 현재 수정 상태 (reduce_common.cpp)
```
INT8 MEAN 진입
  ↓
IsGlobalAvgPool() 검사
  ├─ 조건 충족 (input 4D, axes={1,2}, H*W≤255, output [N,1,1,C])
  │   → EvalGlobalAvgPoolSIMD_INT8()
  │       __SXTB16로 4채널 packed load/unpack
  │       INT32 temp_sum 누산
  │       (sum - input_zp*HW) / HW → arm_nn_requantize
  │
  └─ 조건 미충족 → 기존 EvalIntegerMean<int8_t>() 유지
```

### 수정 공식 (올바른 양자화 MEAN)
```
mean_adj[c] = (Σq[h,w,c] - input_zp × HW) / HW
output_q[c] = arm_nn_requantize(mean_adj, multiplier, shift) + output_zp
```
- `multiplier/shift`는 `input_scale / output_scale`만 인코딩
- `/ HW` 반드시 직접 수행해야 함 (multiplier에 포함 안 됨)

---

## 7. 실제로 수정한 파일 목록

| 파일 | 수정 내용 |
|---|---|
| `src/tensorflow/lite/micro/micro_profiler.cpp` | `%lu` → `%u` 버그 수정 |
| `src/tensorflow/lite/micro/kernels/reduce_common.cpp` | GAP SIMD fast path 추가 |
| `src/third_party/cmsis_nn/Source/ConvolutionFunctions/arm_convolve_s8.c` | `#pragma GCC optimize("O3,unroll-loops")` 추가 |
| `src/third_party/cmsis_nn/Source/ConvolutionFunctions/arm_nn_mat_mult_kernel_s8_s16.c` | `#pragma GCC optimize("O3,unroll-loops")` 추가 |
| `src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_q7_to_q15_with_offset.c` | `#pragma GCC optimize("O3,unroll-loops")` 추가 |
| `src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mul_core_4x_s8.c` | `#pragma GCC optimize("O3,unroll-loops")` 추가 |
| `src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mul_core_1x_s8.c` | `#pragma GCC optimize("O3,unroll-loops")` 추가 |
| `src/tensorflow/lite/micro/kernels/cmsis_nn/conv.cpp` | `#pragma GCC optimize("O3,unroll-loops")` 추가 |
| `src/tensorflow/lite/micro/kernels/reduce.cpp` | `#pragma GCC optimize("O3,unroll-loops")` 추가 |

---

## 8. 2차 최적화 후보 (소스 근거)

### ① arm_nn_mat_mult_kernel_s8_s16 4-row unrolling
- **현재**: `row_count = output_ch / 2` → 2채널씩
- **목표**: `row_count = output_ch / 4` → 4채널씩, 누산기 8개
- op4(64ch), op5(128ch) 모두 4의 배수 → leftover 없음
- **예상 효과**: 5~12% (함수 호출당 처리량 2배)

```c
// 수정 위치: arm_nn_mat_mult_kernel_s8_s16.c
// 현재
uint16_t row_count = output_ch / 2;
// 목표
uint16_t row_count = output_ch / 4;
// + ch_2_out_0, ch_2_out_1, ch_3_out_0, ch_3_out_1 누산기 4개 추가
```

### ② arm_convolve_s8 4-column im2col
- **현재**: 출력 픽셀 2개씩 버퍼 → mat_mult 호출
- **목표**: 4개씩 → 함수 호출 횟수 절반
- 버퍼 크기 2배 필요 (현재 아레나 60KB 중 11KB만 사용 → 여유 충분)
- **예상 효과**: 3~8%

```c
// 수정 위치: arm_convolve_s8.c
// 현재 조건
if (two_column_buf == buffer_a + 2 * input_ch * kernel_y * kernel_x)
// 목표
if (four_column_buf == buffer_a + 4 * input_ch * kernel_y * kernel_x)
```

---

## 9. 측정 결과 요약

| 단계 | 전체 시간 | 절감률 |
|---|---|---|
| 0차 baseline (CMSIS-NN ON) | 234.365 ms | - |
| 1차 pragma O3 적용 | 151.624 ms | -35.3% |

### Per-layer (baseline → 1차)

| op | baseline (µs) | 1차 (µs) | 절감 |
|---|---|---|---|
| CONV op1 (8ch) | 5,924 | 5,374 | -9.3% |
| CONV op2 (16ch) | 24,782 | 17,859 | -27.9% |
| CONV op3 (32ch) | 20,761 | 13,535 | -34.8% |
| CONV op4 (64ch) | 76,427 | 47,692 | -37.6% |
| CONV op5 (128ch) | 95,815 | 58,356 | -39.1% |
| MEAN (GAP) | 10,230 | 8,520 | -16.7% |

---

## 10. 알아두면 쓸모있는 것들

### arm_nn_requantize 공식
```c
// arm_nnsupportfunctions.h
result = (val * multiplier) >> (31 - shift)
// multiplier: 0~2^31 정수, shift: 0~31
// QuantizeMultiplier()로 real_multiplier → (multiplier, shift) 변환
```

### Arena 메모리 관리
- `GreedyMemoryPlanner`가 텐서 수명 분석 후 재활용
- 우리 모델: 60KB 할당 → 실사용 11,124 bytes (18.5%)
- 텐서 크기 줄여도 추론 시간엔 영향 없음

### Accuracy 검증 주의
- INT8 모델이라 웬만한 수식 오류에도 MNIST는 통과됨
- **반드시 정확한 양자화 공식 적용 후 accuracy 재확인 필요**
- 특히 MEAN SIMD 수정 시 `/HW` 누락하면 saturate 되어도 accuracy 1.0 나올 수 있음

### `__ARM_FEATURE_DSP` vs `ARM_MATH_DSP`
- `ARM_MATH_DSP`: CMSIS-NN 빌드 시스템이 외부에서 정의하는 매크로
- `__ARM_FEATURE_DSP`: GCC가 `-mcpu=cortex-m4` 시 자동 정의
- **tflite-micro `.cpp` 파일에서 DSP intrinsic 쓸 땐 `__ARM_FEATURE_DSP` 사용**
